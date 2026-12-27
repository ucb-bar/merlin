"""Encode resolved command probes for a direct RV32 word stream with channel waits."""

from merlin.contracts.isa.encoding import encode


def image(isa, steps):
    """Build a serialized diagnostic image. Requires an interlocked device and zero domain offsets."""
    modes = {m["id"]: m for m in isa["instructions"]}
    rv = {r["scalar"]["operation"]: r for r in modes.values() if r.get("scalar", {}).get("isa") == "riscv"}
    if isa["xlen"] != 32 or not {"lui", "addi", "ecall"} <= rv.keys():
        raise ValueError("a native probe needs RV32 constants and a halt instruction")
    regfile, = {r["register_file"] for r in rv["addi"]["register_operands"]}
    waits = {name: (wait, rule["channel"]) for wait, rule in isa.get("controllers", {}).items()
             if rule["kind"] == "wait" for name in rule["issues"]}
    data = bytearray()

    def emit(mode, values):
        data.extend(encode(modes.values(), mode["id"], values).to_bytes(4, "little"))

    for step in steps:
        for name, fields in step:
            mode = modes[name]
            args = dict(fields)
            for domain in mode["operand_domains"]:
                if args.pop(domain["name"]) != 0:
                    raise ValueError("requires a materialized base and zero displacement")
                args.update(dict.fromkeys(domain["fields"], 0))
            index = 0
            for operand in mode.get("register_operands", []):
                if operand["register_file"] != regfile:
                    continue
                field = operand["field"]
                value = args[field]
                if operand["access"] != "read" or not 0 <= value < 1 << 32:
                    raise ValueError("expected an unsigned scalar input")
                index += 1
                emit(rv["lui"], dict(rd=index, upper_immediate=((value + 2048) >> 12) & 0xfffff))
                emit(rv["addi"], dict(rd=index, rs1=index, immediate=value & 4095))
                args[field] = index
            emit(mode, args)
            if name in waits:
                wait, channel = waits[name]
                emit(modes[wait], {channel: fields[channel]})
    emit(rv["ecall"], {})
    return bytes(data)


def export(isa, program, out):
    """Emit both arms and the host memory contract. The omitted arm keeps all other commands."""
    from merlin.common.digest import sha256_file
    from merlin.oot.spec_test import INPUT_AT, MARGIN, OUTPUT_AT, OUTPUT_BYTES, SENTINEL

    out.mkdir()
    size = max(program.expected) + 1 + MARGIN
    if size > OUTPUT_BYTES or None in program.expected.values():
        raise ValueError("expected a bounded, fully predicted output")
    control = program.steps[:program.target_step] + program.steps[program.target_step + 1:]
    files = {"program.bin": image(isa, program.steps), "omitted.bin": image(isa, control),
             "initial.bin": bytes([SENTINEL]) * size,
             "expected.bin": bytes(program.expected.get(i, SENTINEL) for i in range(size))}
    for name, data in files.items():
        (out / name).write_bytes(data)
    return {"directory": out.name, "inputs_base": INPUT_AT, "outputs_base": OUTPUT_AT,
            "size": size, "sha256": {name: sha256_file(out / name) for name in files}}
