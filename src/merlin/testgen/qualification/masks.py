"""Build encoded participation witnesses from declared SIMT control roles."""

from merlin.contracts.hardware.components import System
from merlin.contracts.isa.collective import LocalBarrier
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.lane_ops import MaskOp, WarpOp
from merlin.contracts.isa.policy import require_form
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.verification.lane_registers import LaneRegisters, warp_of
from merlin.verification.warp_block import WarpBlock
from merlin.verification.warp_control import ControlStep, WarpTrace
from merlin.verification.warp_orders import Barrier, explore


def _word(cpu: LaneRegisters, mode: Record) -> int:
    """Use the first nonzero registers for the predicate and scalar value or stack token."""
    fields = {f["name"]: OperandField(**f).domain(xlen=mode["width"])[0] for f in mode["operands"]}
    reads = 0
    is_join = MaskOp.read(mode) == MaskOp.JOIN
    for port in mode.get("register_operands", ()):
        if port["access"] == "read":
            reads += 1
        fields[port["field"]] = 2 if is_join or port["access"] == "write" else reads
    return encode(cpu.modes, mode["id"], fields)


def _observe(cpu: LaneRegisters, mode: Record, join: Record | None, predicate: int) -> Record:
    warp = cpu.warp
    full = (1 << warp.width) - 1
    cpu.registers.clear()
    for port in mode.get("register_operands", ()):
        bank = port["register_file"]
        cpu.registers[bank, 1] = tuple(predicate >> i & 1 for i in range(warp.width))
        cpu.registers[bank, 2] = tuple(1 << i for i in range(warp.width))
    trace = WarpTrace(cpu, full)
    rows = []

    def step(op: Record, pc: int) -> ControlStep:
        word = _word(cpu, op)
        result = trace.issue(word, pc)
        if not isinstance(result, ControlStep) or result.instruction != op["id"]:
            raise ValueError("expected mask control")
        rows.append({"instruction": result.instruction, "word": hex(word), "pc": pc, "active": hex(result.after),
                     "redirect": result.redirect, "marker": result.marker})
        return result

    step(mode, 0)
    if join:
        first = step(join, 64)
        if first.redirect is not None:
            step(join, 64)
        if trace.active != full:
            raise ValueError("branch did not restore the original active threads")
    trace.finish()
    return {"predicate": hex(predicate), "initial": hex(full), "steps": rows}


def _collective(design: Design, cpu: LaneRegisters, mode: Record) -> Record:
    rule = LocalBarrier.read(mode)
    limits = cpu.warp.block
    if limits is None:
        raise ValueError("missing block limits")
    count = min(limits.max_warps, limits.max_participants, 2)
    block = WarpBlock(design, [(1 << cpu.warp.width) - 1] * count)
    context, slot = rule.contexts - 1, (rule.slots or limits.barrier_ids) - 1
    block.bind(context, slot, tuple(range(count)))
    bank = mode["register_operands"][0]["register_file"]
    word = encode(cpu.modes, mode["id"], {rule.selector: 1, rule.count: 2})
    selector = (slot << rule.id_shift) | context
    for warp in block.warps:
        warp.cpu.registers[bank, 1] = (selector,) * cpu.warp.width
        warp.cpu.registers[bank, 2] = (count,) * cpu.warp.width
    event = Barrier(word, dict.fromkeys(rule.drains, True))
    orders = explore(block, [(event, event)] * count, lambda b: b.waiting, budget=32)
    if not orders.invariant or orders.completed != count**2:
        raise ValueError("barrier release depends on participant issue order")
    for held in rule.drains:
        step = block.barrier(0, word, ready={k: k != held for k in rule.drains})
        if step.pending != (held,) or step.waiting or step.released:
            raise ValueError(f"unexpected arrival before {held} drained")
    for generation in range(2):
        order = list(range(count))[::1 if generation == 0 else -1]
        for index, wid in enumerate(order):
            step = block.barrier(wid, word, ready=dict.fromkeys(rule.drains, True))
            if index + 1 == count:
                if step.generation != generation + 1 or step.released != set(order):
                    raise ValueError("missing barrier release")
            elif step.released or step.waiting != set(order[:index + 1]):
                raise ValueError("premature barrier release")
    block.finish()
    return {"word": hex(word), "selector": selector, "participants": count,
            "drain_holds": list(rule.drains), "generations": 2, "completion_orders": orders.completed}


def qualify_cluster(system: System, design: Design) -> Record:
    """Exercise one full-cluster counter at minimum and maximum uniform occupancy."""
    if not system.fabric or not (link := system.fabric.collective):
        raise ValueError("missing collective profile")
    issuer = system.component(system.fabric.issuer)
    rule = dict(issuer.barriers)[link.instruction]
    family = warp_of(design)
    limits = family.block
    if not limits or limits.barrier_scope != "cluster":
        raise ValueError("requires a cluster-wide counter")
    cores = sum(issuer in c.components for c in system.cores)
    maximum = min(limits.max_warps, limits.max_participants // cores)
    slots = rule.slots or limits.barrier_ids
    if not maximum or maximum * cores > 128:
        return {"status": "blocked", "reason": "uniform cluster exceeds probe bounds"}
    cases = []
    modes = design.isa["instructions"]
    mode = next(m for m in modes if m["id"] == link.instruction)
    word = encode(modes, link.instruction, {rule.selector: 1, rule.count: 2})
    bank = mode["register_operands"][0]["register_file"]
    for count in sorted({1, maximum}):
        total = count * cores
        block = WarpBlock(design, [(1 << family.width) - 1] * total, cluster=system)
        participants = tuple(range(total))
        for slot in sorted({0, slots - 1}):
            block.bind(0, slot, participants)
            for warp in block.warps:
                warp.cpu.registers[bank, 1] = (slot << rule.id_shift,) * family.width
                warp.cpu.registers[bank, 2] = (total,) * family.width
            for phase in range(2):
                order = participants[::1 if phase == 0 else -1]
                for index, wid in enumerate(order):
                    step = block.barrier(wid, word, ready=dict.fromkeys(rule.drains, True), generation=phase)
                    if index + 1 < total:
                        if step.released or step.waiting != set(order[:index + 1]):
                            raise ValueError("cluster barrier released early")
                    elif step.released != set(participants) or step.generation != phase + 1:
                        raise ValueError("incomplete cluster release")
            cases.append({"warps_per_core": count, "participants": total, "slot": slot, "generations": 2})
        block.finish()
    return {"status": "checked_cpu", "instruction": link.instruction, "word": hex(word),
            "cores": cores, "physical_slots": limits.barrier_ids, "portable_slots": slots,
            "cases": cases, "memory_visibility_checked": False, "device_executed": False}


def _flow(design: Design, cpu: LaneRegisters, mode: Record) -> list[Record]:
    """Exercise unequal leaders, signed displacements and partial-lane writeback."""
    op = WarpOp.read(mode)
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    ports = mode["register_operands"]
    args: dict[str, int] = {}
    for port in ports:
        key = port["field"]
        options = fields[key].domain(xlen=cpu.xlen)
        index = next((i for i in options if i not in args.values() and (i or not port["hardwired_zero"])), None)
        if index is None:
            raise ValueError("control witness requires distinct writable registers")
        args[key] = index
    width = cpu.warp.width
    size = mode["width"] // 8
    cases: list[Record] = []
    if op.spawns:
        if cpu.warp.block is None:
            raise ValueError("missing warp capacity")
        word = encode(cpu.modes, mode["id"], args)
        for count in sorted({1, cpu.warp.block.max_warps}):
            block = WarpBlock(design, (1,))
            for port, value in zip(ports, (count, 4 * size), strict=True):
                key = port["register_file"], args[port["field"]]
                block.warps[0].cpu.registers[key] = (value,) + (None,) * (width - 1)
            start = block.spawn(word)
            cases.append({"word": hex(word), "count": count, "entry": start.entry,
                          "children": list(start.children), "masks": list(block.masks)})
            block.finish()
        return cases
    high = 1 << (cpu.xlen - 1)
    full = (1 << width) - 1
    zeros, sign = (0,) * width, (high,) * width
    trials = [(1, size, zeros, zeros), (1 << (width - 1), -size, sign, zeros), (full, size, zeros, sign)]
    if op.conditional and width > 1:
        # Make the first and last comparisons disagree. Separate the target from fallthrough.
        for first in (0, 1):
            left = (first,) + (1 - first,) * (width - 1)
            trials.append((full, 2 * size, left, (1,) * width))
    for mask, offset, lhs, rhs in trials:
        cpu.registers.clear()
        values = iter((lhs, rhs))
        for port in ports:
            if port["access"] == "read":
                cpu.registers[port["register_file"], args[port["field"]]] = next(values)
        if op != WarpOp.ACTIVE:
            domain, = mode["operand_domains"]
            if not domain["minimum"] <= offset <= domain["maximum"]:
                raise ValueError("control witness displacement does not fit")
            for key in domain["fields"]:
                offset, args[key] = divmod(offset, 1 << fields[key].bit_width)
        word = encode(cpu.modes, mode["id"], args)
        result = WarpTrace(cpu, mask).issue(word, 4 * size)
        if not isinstance(result, ControlStep) or result.after != mask:
            raise ValueError("unexpected control update")
        cases.append({"word": hex(word), "active": mask, "redirect": result.redirect,
                      "writeback": [list(cpu.registers[p["register_file"], args[p["field"]]])
                                    for p in ports if p["access"] == "write"]})
        if op.conditional:
            cases[-1].update(left=list(lhs), right=list(rhs))
    return cases


def qualify_masks(design: Design) -> dict[str, Record]:
    modes = [m for m in design.isa["instructions"] if "mask_control" in m or "local_barrier" in m or "warp_operation" in m]
    if not modes:
        return {}
    try:
        cpu = LaneRegisters(design)
    except ValueError as error:
        return {m["id"]: {"status": "blocked", "reason": str(error)} for m in modes}
    joins = [m for m in modes if "mask_control" in m and MaskOp.read(m) == MaskOp.JOIN
             and m["id"] not in cpu.rules and m.get("availability", "available") == "available"]
    rows: dict[str, Record] = {}
    for mode in modes:
        name = mode["id"]
        row: Record = {"device_executed": False, "fx_match": False}
        rows[name] = row
        try:
            require_form(cpu.rules, name)
            if mode.get("availability", "available") != "available":
                raise ValueError("unavailable control")
            if "warp_operation" in mode:
                row.update(status="checked_cpu", examples=_flow(design, cpu, mode))
                continue
            if "local_barrier" in mode:
                row.update(status="checked_cpu", barrier=_collective(design, cpu, mode))
                continue
            op = MaskOp.read(mode)
            if op == MaskOp.JOIN:
                row.update(status="blocked", reason="no checked split")
                continue
            join = None
            if op in (MaskOp.SPLIT, MaskOp.SPLIT_NOT):
                if len(joins) != 1:
                    raise ValueError("expected one available join for this split")
                join = joins[0]
            full = (1 << cpu.warp.width) - 1
            examples = [_observe(cpu, mode, join, p) for p in sorted({0, 1, full ^ 1, full})]
            row.update(status="checked_cpu", examples=examples, joins=join["id"] if join else None)
        except ValueError as error:
            row.update(status="blocked", reason=str(error))
    for join in joins:
        name = join["id"]
        if sources := [key for key, case in rows.items() if case.get("joins") == name]:
            rows[name] = {"device_executed": False, "fx_match": False, "status": "checked_cpu", "splits": sources}
    return rows
