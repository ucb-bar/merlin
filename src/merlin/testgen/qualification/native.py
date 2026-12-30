"""Encode resolved command probes for a direct RV32 word stream with channel waits."""

from collections.abc import Sequence
from struct import iter_unpack

from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.operands import is_setting
from merlin.contracts.isa.setting_effects import schedule, schedule_words
from merlin.contracts.isa.stream import read_conflict, stream_rules
from merlin.contracts.model import Design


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
    rules = stream_rules(isa)
    data = bytearray()
    for name, fields in words:
        if conflict := read_conflict(rules.get(name, {}), fields):
            raise ValueError(f"{name}: {conflict}")
        data.extend(encode(isa["instructions"], name, fields).to_bytes(4, "little"))
    return bytes(data)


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


def _drains(design: Design) -> dict[str, int]:
    """Leave a full tile between dependent diagnostics, including the last result row."""
    software = design.software
    timing = software.get("timing")
    if not timing or timing["issue_period"] != 1:
        raise ValueError("explicit drains require declared single-cycle issue")
    drains = dict(timing["transfers"])
    for mapping, tracker in timing["mappings"].items():
        product = max(tracker["weight_read_cycles"], tracker["last_row_launch"] + 2,
                      tracker["last_result_cycles"] + 1)
        for stage in software["mappings"][mapping]["stages"]:
            name, role = stage["instruction"], stage["role"]
            if role in ("first_product", "next_product"):
                cycles = product
            elif role in ("load_weights", "load_seed", "readout"):
                cycles = tracker["rows"] + 1
            else:
                continue
            drains[name] = max(drains.get(name, 0), cycles)
    return drains


def serial_image(
    design: Design, steps: Sequence[Sequence[tuple[str, dict[str, int]]]],
) -> tuple[bytes, dict[str, int], list[str]]:
    """Delay after each timed operation. Channel waits remain explicit in both images."""
    isa = design.isa
    modes = {m["id"]: m for m in isa["instructions"]}
    gaps = [m for m in modes.values() if m.get("issue_effect", {}).get("kind") == "issue_gap"]
    if len(gaps) != 1:
        raise ValueError("expected a single issue gap instruction")
    gap, = gaps
    count = gap["issue_effect"]["count"]
    if len(gap["operands"]) != 1 or gap["operands"][0]["name"] != count:
        raise ValueError("expected one immediate cycle count")
    field = gap["operands"][0]
    limit = field.get("maximum", (1 << field["width"]) - 1)
    limit -= limit % field.get("step", 1)
    waited = {name for rule in isa.get("controllers", {}).values() if rule["kind"] == "wait" for name in rule["issues"]}
    drains = _drains(design)
    commands, used, padded = [], {}, set()
    for group in steps:
        for key, fields in group:
            commands.append((key, fields))
            mode = modes[key]
            rule = mode.get("issue_effect", {})
            if key in drains:
                cycles = drains[key]
            elif rule.get("kind") == "load_setting":
                cycles = max(rule["latency"], rule["interval"])
            elif key in waited or is_setting(mode) or key == gap["id"]:
                continue
            elif not mode.get("scalar") and mode.get("register_operands") and mode.get("cases") and limit:
                # A test can try the widest encodable delay. It gives no static completion bound.
                cycles = limit
                padded.add(key)
            else:
                raise ValueError(f"{key}: no declared serial completion interval")
            commands.append((gap["id"], {count: cycles}))
            used[key] = cycles
    binary = image(isa, [commands])
    capacity = design.software["programming"].get("image_capacity", {}).get("imem_bytes")
    if not capacity or len(binary) > capacity:
        raise ValueError("serial diagnostic requires sufficient declared instruction memory")
    # Materializing constants can introduce scalar writes between two loads. Verify the
    # actual issued registers, including the setup instructions on either side of a gap.
    if any("load_port" in mode for mode in modes.values()):
        for _ in schedule_words(isa, (word for word, in iter_unpack("<I", binary))):
            pass
    return binary, used, sorted(padded)


def export(design, program, out, *, omitted_expected=None):
    """Emit both arms and the host memory contract. The omitted arm keeps all other commands."""
    from merlin.common.digest import sha256_file
    from merlin.oot.spec_test import INPUT_AT, MARGIN, OUTPUT_AT, OUTPUT_BYTES, SENTINEL

    out.mkdir()
    size = max(program.expected) + 1 + MARGIN
    if size > OUTPUT_BYTES or None in program.expected.values():
        raise ValueError("expected a bounded, fully predicted output")
    isa = design.isa
    control = program.steps[:program.target_step] + program.steps[program.target_step + 1:]
    files = {"program.bin": image(isa, program.steps), "omitted.bin": image(isa, control),
             "initial.bin": bytes([SENTINEL]) * size,
             "expected.bin": bytes(program.expected.get(i, SENTINEL) for i in range(size))}
    if omitted_expected is not None:
        if omitted_expected.keys() != program.expected.keys() or None in omitted_expected.values():
            raise ValueError("control and program must predict the same output locations")
        files["omitted-expected.bin"] = bytes(omitted_expected.get(i, SENTINEL) for i in range(size))
    try:
        timed, delays, padded = serial_image(design, program.steps)
        omitted, _, _ = serial_image(design, control)
    except ValueError as error:
        serial = {"status": "blocked", "reason": str(error)}
    else:
        files.update({"serial.bin": timed, "serial-omitted.bin": omitted})
        serial = {"status": "emitted", "delay_cycles": delays, "unmodeled_timing": padded}
        for name, pool in design.software["programming"].get("writeback", {}).items():
            claims = {key: claim for key, claim in pool["instructions"].items() if key in delays}
            if claims:
                serial.setdefault("writeback", {})[name] = {"capacity": pool["capacity"], "instructions": claims}
    for name, data in files.items():
        (out / name).write_bytes(data)
    return {"directory": out.name, "serial": serial, "inputs_base": INPUT_AT, "outputs_base": OUTPUT_AT,
            "size": size, "sha256": {name: sha256_file(out / name) for name in files}}
