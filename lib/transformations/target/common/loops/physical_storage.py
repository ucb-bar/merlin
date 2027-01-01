"""Check command operands against ISA/RTL-bound local storage effects."""

from collections import defaultdict

from xdsl.dialects import arith, builtin, func, scf

from merlin.compiler.schedule.derive import from_design, load_facts
from merlin.compiler.target.common.loops.scf_commands import (
    _command,
    _completion_binding,
    _entry,
    verify_scf_commands,
)
from merlin.contracts.isa.command_binding import Target, load_command_binding


def _constant(name, tensor, values, operation):
    value = values[0]
    producer = value.owner
    if (tensor is not None or type(producer) is not arith.ConstantOp
            or not isinstance(producer.value, builtin.IntegerAttr)):
        raise ValueError(f"{name}: physical storage requires a constant SSA operand")
    use = operation
    while use is not None and use.parent is not producer.parent:
        use = use.parent_op()
    if use is None or not producer.is_before_in_block(use):
        raise ValueError(f"{name}: constant operand does not dominate its use")
    return producer.value.value.data


def _environment(instruction, layout, target, operation, operands):
    """Keep instruction fields separate from contents of selected host registers."""
    if layout.forms or any(field["form"] is not None or field["from"] != "word" for field in layout.fields):
        raise ValueError("register payload forms require a separate encoding proof")
    host = target.spec["host_registers"]
    registers = {operand["field"]: operand for operand in instruction.get("register_operands", ())
                 if operand["register_file"] == host}
    fields = {field["name"]: field for field in instruction.get("operands", ()) if field["name"] not in registers}
    declared = {field["name"] for field in layout.fields}
    if (declared != fields.keys() or set(layout.registers) != registers.keys()
            or any(operand["access"] != "read" or operand.get("enable") or operand["span"] != 1
                   for operand in registers.values())):
        raise ValueError("storage proof requires unconditional single-register inputs and ordinary word fields")

    provided = {name for name, _, _ in operands}
    required = declared | registers.keys()
    if provided != required:
        raise ValueError(f"missing operands {sorted(required - provided)}; unexpected operands {sorted(provided - required)}")
    values = {name: _constant(name, tensor, uses, operation) for name, tensor, uses in operands}
    for name, field in fields.items():
        lo = field.get("minimum", 0)
        hi = field.get("maximum", (1 << field["width"]) - 1)
        if not lo <= values[name] <= hi or values[name] % field.get("step", 1):
            raise ValueError(f"{name}: word field is outside its ISA domain")
    contents = {name: values[name] for name in registers}
    if any(not 0 <= value < 1 << target.machine.xlen for value in contents.values()):
        raise ValueError(f"host register contents must be unsigned {target.machine.xlen}-bit bit patterns")
    return {name: values[name] for name in sorted(fields)}, contents


def _intervals(regions):
    """Compare exact unions of global rows separately for each access mode."""
    by_memory = defaultdict(list)
    for memory, writes, first, end in regions:
        by_memory[memory, writes].append((first, end))
    result = []
    for (memory, writes), spans in sorted(by_memory.items()):
        merged = []
        for first, end in sorted(spans):
            if merged and first <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(merged[-1][1], end)
            else:
                merged.append((first, end))
        result.extend({"memory": memory, "access": "write" if writes else "read", "rows": [first, end]}
                      for first, end in merged)
    return result


def _prove_command(operation, call, operands, events, instructions, target, machine):
    name = call.instr
    rtl_name = machine.decoded[name] if name in machine.decoded else None
    if rtl_name is None:
        raise ValueError("command has no joined ISA/RTL decode")
    effect = target.effects.get(rtl_name)
    if effect is None or effect.scope is not None or effect.unmodeled_register_files:
        raise ValueError("command has no complete modeled local effects")
    if rtl_name in target.hardware_loops:
        raise ValueError("hardware loops require a separate expansion and effects proof")
    fields, registers = _environment(instructions[name], target.layouts[rtl_name], target, operation, operands)
    env = {**target.constants, **fields, **registers}
    actual = effect.evaluate(env, set(), None, None)
    if "unknown" in actual:
        raise ValueError(actual["unknown"])
    if (("issues" in actual) != bool(call.produces)
            or ("completes" in actual) != bool(events)):
        raise ValueError("command event disagrees with the modeled issue or completion effect")
    if len(events) > 1:
        raise ValueError("physical storage requires one launched transfer per qualified wait")

    measured = []
    for key, writes in (("local_reads", False), ("local_writes", True)):
        for region in actual[key]:
            measured.append((region["memory"], writes, *region["rows"]))
    expected = _intervals(measured)
    for memory, writes, first, end in measured:
        if writes and any(other == memory and not mode and first < stop and start < end
                          for other, mode, start, stop in measured):
            raise ValueError("overlapping read and write rows require a separate in-place effect law")
    for stage in call.stages:
        if stage.depth != 1 or stage.bank is not None:
            raise ValueError("physical storage requires depth-one backing rows without a separate bank annotation")
    declared = _intervals((s.memory, s.writes, s.row, s.row + s.rows) for s in call.stages)
    if expected != declared:
        raise ValueError(f"declared Stage rows/access {declared} differ from decoded effects {expected}")

    # The effect recipes may also describe host reads and writes. Prove an
    # address only without incoming configuration; never assume reset values.
    reads = target.memory_reads.get(rtl_name)
    writes = target.memory_writes.get(rtl_name) if effect.host_write else None
    host = {}
    mask = (1 << (target.host_address_bits or target.machine.xlen)) - 1
    for key, footprint in (("reads", reads), ("writes", writes)):
        if footprint is None:
            continue
        missing = footprint.names - set(env) - {name for name, _ in footprint.values}
        host[key] = ({"unknown": "device configuration unavailable", "inputs": sorted(missing)}
                     if missing else footprint.evaluate(env, mask))
    return {
        "instruction": name, "rtl_command": rtl_name, "word_fields": fields, "register_contents": registers,
        "intervals": expected, "read_regions": actual["local_reads"], "write_regions": actual["local_writes"],
        "channel_effects": {key: actual[key] for key in ("issues", "completes") if key in actual},
        "host_footprints": host,
    }


def _check_channels(block, proofs):
    """A channel-scoped wait cannot hide a second live transfer on that channel."""
    pending = set()
    for operation in block.ops:
        if type(operation) is scf.ForOp:
            if operation.iter_args or pending:
                raise ValueError("physical storage requires loops with no carried DMA channels")
            _check_channels(operation.body.block, proofs)
        elif type(operation) is func.CallOp:
            effects = proofs[operation]["channel_effects"]
            if "issues" in effects:
                channel = effects["issues"]
                if channel in pending:
                    raise ValueError(f"DMA channel {channel} is reused before its qualified wait")
                pending.add(channel)
            if "completes" in effects:
                channel = effects["completes"]
                if channel not in pending:
                    raise ValueError(f"DMA channel {channel} has no locally pending launch")
                pending.remove(channel)
    if pending:
        raise ValueError("every DMA channel must complete within its lexical block")


def verify_scf_command_storage(module, design, facts, commands, *, max_operations=65536):
    """Bind Stage rows to each constant command site before checking lifetimes.

    Proof coordinates are absolute rows of a joined physical backing. Register
    contents in SCF are distinct from register numbers chosen by an emitter.
    """
    if type(max_operations) is not int or not 1 <= max_operations <= 1_000_000:
        raise ValueError("physical storage requires an explicit bounded operation budget")
    facts = load_facts(facts)
    if facts is None:
        raise ValueError("physical storage requires the selected RTL facts")
    target = commands if isinstance(commands, Target) else load_command_binding(commands, facts)
    machine = from_design(design, facts, target)
    # Check lifetimes first. A wait can only qualify a launch whose operand
    # widths and declared stage rows match the physical instruction.
    report = verify_scf_commands(module, max_operations=max_operations)
    instructions = {i["id"]: i for i in design.isa["instructions"]}
    checked = {}
    has_storage = False
    entry = _entry(module)
    for index, operation in enumerate(entry.walk()):
        if type(operation) is not func.CallOp:
            continue
        call, operands, events = _command(operation)
        try:
            proof = _prove_command(operation, call, operands, events, instructions, target, machine)
        except (ValueError, ArithmeticError) as error:
            raise ValueError(f"{call.instr} at operation {index}: {error}") from None
        checked[operation] = {"operation": index, **proof}
        has_storage |= bool(proof["intervals"])
    if not has_storage:
        raise ValueError("physical storage requires a command with a proved local range")
    report["completion_binding"] = _completion_binding(entry, machine, max_operations=max_operations)
    _check_channels(entry.body.block, checked)
    report["physical_storage_binding"] = {
        "effect_identity": target.effect_identity,
        "design_sha256": design.sha256,
        "row_scope": "backing absolute, end exclusive",
        "command_word_scope": "ISA fields and SSA register contents before encoding",
        "host_ownership": "NOT_ESTABLISHED",
        "bank_address_translation": "NOT_ESTABLISHED",
        "commands": list(checked.values()),
    }
    return report
