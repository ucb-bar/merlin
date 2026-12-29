"""Encode resolved command probes for a direct RV32 word stream with channel waits."""

from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.setting_effects import schedule


def _words(isa, steps, omit_wait):
    modes = {m["id"]: m for m in isa["instructions"]}
    rv = {r["scalar"]["operation"]: r for r in modes.values() if r.get("scalar", {}).get("isa") == "riscv"}
    if isa["xlen"] != 32 or not {"lui", "addi", "ecall"} <= rv.keys():
        raise ValueError("a native probe needs RV32 constants and a halt instruction")
    regfile, = {r["register_file"] for r in rv["addi"]["register_operands"]}
    waits = {name: (wait, rule["channel"]) for wait, rule in isa.get("controllers", {}).items()
             if rule["kind"] == "wait" for name in rule["issues"]}
    omitted = False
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
                yield rv["lui"]["id"], {"rd": index, "upper_immediate": ((value + 2048) >> 12) & 0xfffff}
                yield rv["addi"]["id"], {"rd": index, "rs1": index, "immediate": value & 4095}
                args[field] = index
            yield name, args
            if name in waits:
                wait, channel = waits[name]
                if name == omit_wait:
                    if omitted:
                        raise ValueError("expected one wait to omit")
                    omitted = True
                    yield rv["addi"]["id"], {"rd": 0, "rs1": 0, "immediate": 0}
                else:
                    yield wait, {channel: fields[channel]}
    if omit_wait is not None and not omitted:
        raise ValueError("no matching wait to omit")
    yield rv["ecall"]["id"], {}


def _encode(isa, words):
    return b"".join(encode(isa["instructions"], name, fields).to_bytes(4, "little") for name, fields in words)


def image(isa, steps):
    """Build a serialized diagnostic image. Requires an interlocked device or explicit spacing."""
    return _encode(isa, _words(isa, steps, None))


def delay(isa, cycles):
    """Spend this many cycles, including issue of the gap instruction itself."""
    if cycles < 1:
        raise ValueError("the gap instruction itself takes one cycle")
    gap, = [m for m in isa["instructions"] if m.get("issue_effect", {}).get("kind") == "issue_gap"]
    return gap["id"], {gap["issue_effect"]["count"]: cycles - 1}


def issue_cases(design, steps, *, omit_wait=None):
    """Serialize at the earliest legal issue. Vary one constrained command at a time.

    Count actual scalar setup and waits. Replace a requested wait with a one-word
    no-op so the completion control changes no other issue position.
    """
    isa, timing = design.isa, design.software["timing"]
    if timing["issue_period"] != 1:
        raise ValueError("cycle boundary probes require single-cycle issue")
    words = list(_words(isa, steps, omit_wait))
    starts = schedule(isa, words, interlocked=True, timing=timing)
    gaps = {i: row["stalls"] for i, row in enumerate(starts) if row["stalls"]}

    def build(index=None, offset=0):
        result = []
        for i, op in enumerate(words):
            gap = gaps.get(i, 0) + (offset if i == index else 0)
            if gap:
                result.append(delay(isa, gap))
            result.append(op)
        return _encode(isa, result)

    yield None, 0, build()
    if omit_wait is not None:
        return
    scalar = {m["id"] for m in isa["instructions"] if m.get("scalar", {}).get("isa") == "riscv"}
    previous = None
    for index, (name, _) in enumerate(words):
        if index in gaps:
            for offset in (-1, 1):
                yield (previous, name), offset, build(index, offset)
        if name not in scalar:
            previous = name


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
