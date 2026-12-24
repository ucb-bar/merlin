"""Schedule the standard MLIR host/device graph at its placed boundary.

Host regions execute in program order and preserve their effects.
A device call completes with all its results in host storage. The schedule
only records residency eligibility until an OOT backend can prove realization.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from xdsl.dialects import builtin, func, scf
from xdsl.ir import Block, Region
from xdsl.utils.exceptions import VerifyException

from merlin.common.digest import sha256_text
from merlin.compiler.dialects.schedule import (
    DispatchOp, HostOp, ProgramOp, ScheduleForOp, ScheduleIfOp, ScheduleReturnOp, get_dialect,
)
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.runtime.graph import assemble_regions

FILENAME = "program-schedule.mlir"
OPERATION = "schedule.operation"
CAPTURES = "schedule.captures"
OWNED_CARRY = "schedule.owned_carry"


@dataclass(frozen=True)
class ProgramSchedule:
    module: builtin.ModuleOp

    @property
    def text(self) -> str:
        return ir.print_generic(self.module)

    @property
    def sha256(self) -> str:
        return sha256_text(self.text)

    @property
    def dispatch_symbols(self) -> tuple[str, ...]:
        program = self.module.body.block.first_op
        return tuple(op.callee.data for op in program.walk() if isinstance(op, DispatchOp))

    def record(self) -> dict:
        program = self.module.body.block.first_op
        graph, tiles = self._graph_record(program.body.block, ())
        requests = [
            {key: value.value.data if isinstance(value, builtin.IntegerAttr) else value.data
             for key, value in request.data.items()}
            for request in program.residency_requests
        ]
        for request in requests:
            producer, consumer = (graph["steps"][tiles[request[port]]] for port in ("producer", "consumer"))
            value = producer["outputs"][0] if request["kind"] == "retain_rounded_partial" else producer["inputs"][1]
            request.update(
                producer_operation=producer["operation"], consumer_operation=consumer["operation"],
                value=value, fallback="host",
            )
        return {"schema": "merlin.program_schedule.v1", "entry": program.entry.data,
                "residency_requests": requests, "source_sha256": program.source_sha256.data, "sha256": self.sha256,
                **graph}

    @staticmethod
    def _graph_record(body, path, captures=()):
        arguments = (*body.args, *captures)
        indices = {value: index for index, value in enumerate(arguments)}
        steps, tiles = [], []
        lifetimes = [{"value": index, "type": str(value.type), "producer": None, "consumers": [], "return_ports": []}
                     for index, value in enumerate(arguments)]
        for step in tuple(body.ops)[:-1]:
            reads = [indices[value] for value in step.operands]
            captures = ()
            if isinstance(step, (scf.IfOp, scf.ForOp)):
                # Capture metadata projects native SSA references into graph port order.
                capture_slots = list(step.attributes[CAPTURES].get_values())
                by_slot = dict(enumerate(indices))
                captures = tuple(by_slot[index] for index in capture_slots)
                reads.extend(capture_slots)
            first = len(indices)
            writes = list(range(first, first + len(step.results)))
            indices.update(zip(step.results, writes, strict=True))
            current = len(steps)
            for port, value in enumerate(reads):
                lifetimes[value]["consumers"].append([current, port])
            if isinstance(step, (scf.IfOp, scf.ForOp)):
                operation = step.attributes[OPERATION].value.data
                placement = {"operation": operation}
                if isinstance(step, scf.ForOp):
                    placement.update(loop=ProgramSchedule._graph_record(
                        step.body.block, (*path, operation, 0), captures)[0], initial_count=len(step.iter_args))
                    if OWNED_CARRY in step.attributes:
                        placement["owned_carry"] = step.attributes[OWNED_CARRY].value.data
                else:
                    placement["branches"] = [ProgramSchedule._graph_record(
                        branch.block, (*path, operation, index), captures)[0]
                        for index, branch in enumerate(step.regions)]
            elif isinstance(step, DispatchOp):
                placement = {"operation": step.operation.value.data, "callee": step.callee.data,
                             "unit": step.unit.data, "mapping": step.mapping.data,
                             "eligible_results": list(step.eligible_results.get_values()), "completion": "host"}
                if path:
                    placement["path"] = [*path, step.operation.value.data]
                if step.bound_tile.value.data:
                    tiles.append(len(steps))
            elif isinstance(step, ScheduleIfOp):
                operation = step.operation.value.data
                placement = {"operation": operation, "branches": [ProgramSchedule._graph_record(
                    branch.block, (*path, operation, index))[0] for index, branch in enumerate(step.regions)]}
            elif isinstance(step, ScheduleForOp):
                operation = step.operation.value.data
                placement = {"operation": operation, "loop": ProgramSchedule._graph_record(
                    step.body.block, (*path, operation, 0))[0], "initial_count": len(step.initial)}
                if step.owned_carry is not None:
                    placement["owned_carry"] = step.owned_carry.value.data
            else:
                placement = {"operations": list(step.operations.get_values())}
            steps.append({"inputs": reads, "outputs": writes, **placement})
            for port, (index, result) in enumerate(zip(writes, step.results, strict=True)):
                lifetimes.append({"value": index, "type": str(result.type), "producer": [current, port],
                                  "consumers": [], "return_ports": []})
        returns = [indices[value] for value in body.last_op.operands]
        for port, value in enumerate(returns):
            lifetimes[value]["return_ports"].append(port)
        return {"input_count": len(arguments), "steps": steps, "returns": returns, "values": lifetimes}, tiles


def dispatch_steps(graph):
    """Enumerate lexical dispatch sites; execution chooses one branch dynamically."""
    for step in graph["steps"]:
        if "callee" in step:
            yield step
        for branch in step.get("branches", ()):
            yield from dispatch_steps(branch)
        if "loop" in step:
            yield from dispatch_steps(step["loop"])


def _branch_scope(graph, path):
    """Resolve lexical branch operations and reject recurrent contexts."""
    for operation, branch in zip(path[::2], path[1::2], strict=True):
        step = next(step for step in graph["steps"] if step.get("operation") == operation)
        if "loop" in step:
            raise ValueError("a dispatch group cannot execute inside a loop")
        graph = step["branches"][branch]
    return graph


@dataclass(frozen=True)
class DispatchGroup:
    indices: tuple[int, ...]
    unit: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    omitted: tuple[int, ...]
    path: tuple[int, ...] = ()


def group_candidates(schedule: ProgramSchedule, *, max_members=8, limit=64) -> dict:
    """Enumerate bounded contiguous groups for a backend's physical admission check."""
    if (type(max_members) is not int or not 2 <= max_members <= 32
            or type(limit) is not int or not 1 <= limit <= 4096):
        raise ValueError("group candidate bounds require 2..32 members and 1..4096 candidates")
    record = schedule.record()
    steps = tuple(dispatch_steps(record))
    scopes = {}
    candidates = []
    for first in range(len(steps) - 1):
        unit = steps[first]["unit"]
        path = tuple(steps[first].get("path", ())[:-1])
        if path not in scopes:
            try:
                scopes[path] = _branch_scope(record, path)
            except ValueError:
                scopes[path] = None  # Repeated lexical blocks cannot form a group.
        if scopes[path] is None:
            continue
        for end in range(first + 2, min(first + max_members, len(steps)) + 1):
            tail = steps[end - 1]
            if tail["unit"] != unit or tuple(tail.get("path", ())[:-1]) != path:
                break
            try:
                checked = _group(record, steps, range(first, end), graph=scopes[path])
            except ValueError:
                # Disconnected prefixes can meet at a later member. Continue
                # the bounded scan so independent quantizers can feed one dot.
                continue
            if len(candidates) == limit:
                return {"groups": candidates, "limit_reached": True, "max_members": max_members}
            candidates.append(checked)
    return {"groups": candidates, "limit_reached": False, "max_members": max_members}


def group(schedule: ProgramSchedule, indices: Sequence[int]) -> DispatchGroup:
    """Derive the ABI of a contiguous, connected same-target group.

    Keep every externally observed result in producer/port order. Unused
    results retain their ABI slots so grouping does not erase a declared result.
    """
    plan = schedule.record()
    return _group(plan, tuple(dispatch_steps(plan)), indices)


def _group(plan, dispatches, indices, *, graph=None):
    indices = tuple(indices)
    if (len(indices) < 2 or any(type(i) is not int for i in indices)
            or indices != tuple(range(indices[0], indices[0] + len(indices)))):
        raise ValueError("a dispatch group requires consecutive dispatch indices")
    if indices[0] < 0 or indices[-1] >= len(dispatches):
        raise ValueError("dispatch group index is outside the program")
    members = [dispatches[index] for index in indices]
    path = tuple(members[0].get("path", ())[:-1])
    if any(tuple(step.get("path", ())[:-1]) != path for step in members):
        raise ValueError("a dispatch group cannot cross a lexical block")
    if graph is None:
        graph = _branch_scope(plan, path)
    operations = {step["operation"] for step in members}
    selected = tuple(graph["values"][step["outputs"][0]]["producer"][0]
                     for step in members if step["outputs"])
    if len(selected) != len(indices):
        raise ValueError("each grouped dispatch must produce a tensor result")
    if selected != tuple(range(selected[0], selected[0] + len(indices))):
        raise ValueError("a dispatch group cannot cross a host operation")
    unit = members[0]["unit"]
    if len({step["unit"] for step in members}) != 1:
        raise ValueError("a dispatch group requires one target")
    if not path and any(operations & {request["producer_operation"], request["consumer_operation"]}
           for request in plan["residency_requests"]):
        raise ValueError("a dispatch group cannot overlap a separately requested residency edge")
    producers = {value: index for index, step in enumerate(members) for value in step["outputs"]}
    adjacent = [set() for _ in members]
    for consumer, step in enumerate(members):
        for value in step["inputs"]:
            if (producer := producers.get(value)) is not None:
                adjacent[producer].add(consumer)
                adjacent[consumer].add(producer)
    reachable, pending = {0}, [0]
    while pending:
        new = adjacent[pending.pop()] - reachable
        reachable.update(new)
        pending.extend(new)
    if len(reachable) != len(members):
        raise ValueError("a dispatch group must follow connected SSA dependencies")
    selected_set = set(selected)
    private, exported = [], []
    for step in members:
        for value in step["outputs"]:
            lifetime = graph["values"][value]
            if (lifetime["consumers"] and not lifetime["return_ports"]
                    and all(consumer in selected_set for consumer, _ in lifetime["consumers"])):
                private.append(value)
            else:
                exported.append(value)
    inputs = tuple(value for step in members for value in step["inputs"] if value not in producers)
    return DispatchGroup(indices, unit, inputs, tuple(exported), tuple(private), path)


def group_ports(schedule: ProgramSchedule, selection: DispatchGroup) -> dict:
    """Inspect group edge ownership and the required visibility of its SSA values."""
    if group(schedule, selection.indices) != selection:
        raise ValueError("group ports require a canonical selection")
    graph = _branch_scope(schedule.record(), selection.path)
    values = graph["values"]

    def describe(indices, storage):
        return [{**values[index], "storage": storage} for index in indices]

    return {
        "borrowed_inputs": describe(selection.inputs, "host"),
        "host_outputs": describe(selection.outputs, "host"),
        "private_values": describe(selection.omitted, "device"),
        "completion": "host_outputs_visible_at_call_return",
    }


def block_graph(block, captures, dispatches, conditionals):
    """Return the operations, values, slots, returned slots, and host and device regions of a block."""
    operations = tuple(block.ops)
    if not operations or not isinstance(operations[-1], (func.ReturnOp, scf.YieldOp)):
        raise ValueError("program schedule requires a standard return or yield")
    values = [*captures, *(value for op in operations[:-1] for value in op.results)]
    slots = {value: i for i, value in enumerate(values)}
    commands = []
    for index, op in enumerate(operations[:-1]):
        reads = [slots[value] for nested in op.walk() for value in nested.operands
                 if value in slots and value not in op.results]
        commands.append({"key": index, "reads": reads, "writes": [slots[value] for value in op.results],
                         "target": "device" if op in dispatches else "host", "intrinsic": op in conditionals})
    returns = tuple(slots[value] for value in operations[-1].operands)
    return operations, values, slots, returns, assemble_regions(commands, returns, inputs=range(len(captures)))


def build(placed: builtin.ModuleOp, *, verified=False) -> ProgramSchedule:
    """Derive executable region order and boundary SSA values from placed IR."""
    return _build(placed, verified=verified, legacy=False)


def _build(placed, *, verified, legacy):
    if not verified:
        outlined.verify(placed)
    entry = ir.entry_function(placed)
    if len(entry.body.blocks) != 1:
        raise ValueError("program schedule requires a single entry block")
    block = entry.body.block
    dispatches = {row.call: row for row in outlined.dispatches(placed)}
    conditionals = set()
    for call in dispatches:
        parent = call.parent_op()
        while isinstance(parent, (scf.IfOp, scf.ForOp)):
            conditionals.add(parent)
            parent = parent.parent_op()
    requests = placed.attributes.get(outlined.REUSE, builtin.ArrayAttr([]))
    if conditionals and requests:
        raise ValueError("residency requests require an unconditional program schedule")
    body = _schedule_block(block, block.args, dispatches, conditionals, legacy=legacy)
    program = ProgramOp.create(
        properties={"entry": entry.sym_name,
                    "source_sha256": builtin.StringAttr(sha256_text(ir.print_generic(placed))),
                    "residency_requests": requests},
        regions=[Region(body)],
    )
    result = builtin.ModuleOp([program])
    result.verify()
    return ProgramSchedule(result)


def _schedule_block(block, captures, dispatches, conditionals, *, legacy, external=(), nested=False):
    body = Block(arg_types=[value.type for value in captures])
    terminator = ScheduleReturnOp if legacy or not nested else scf.YieldOp
    if block is None:
        body.add_op(terminator.create())
        return body
    originals = (*captures, *(value for value, _ in external))
    operations, values, slots, returns, regions = block_graph(block, originals, dispatches, conditionals)
    scheduled = dict(enumerate((*body.args, *(value for _, value in external))))
    graph_slots = {value: index for index, value in enumerate(scheduled.values())} if not legacy else None
    for row in regions:
        keys = row["operations"]
        if row["target"] == "device":
            index, = keys
            op = operations[index]
            dispatch = dispatches[op]
            # Preserve original positional arguments (aliasing and repetition
            # matter) and every ABI result, including currently unused ones.
            reads = [slots[value] for value in op.operands]
            writes = [slots[value] for value in op.results]
            step = DispatchOp.create(
                operands=[scheduled[slot] for slot in reads],
                result_types=[values[slot].type for slot in writes],
                properties={"operation": builtin.IntegerAttr(index, builtin.i64),
                            "callee": dispatch.function.sym_name,
                            "unit": dispatch.attributes["unit"], "mapping": dispatch.attributes["mapping"],
                            "eligible_results": dispatch.attributes["resident_results"],
                            "bound_tile": builtin.BoolAttr.from_bool(dispatch.is_tile)},
            )
        elif (len(keys) == 1 and isinstance(loop := operations[keys[0]], scf.ForOp)
              and loop in conditionals):
            loop_captures = tuple(dict.fromkeys(
                value for op in loop.body.walk() for value in op.operands if value in slots and value not in loop.results
            ))
            initial = tuple(loop.iter_args)
            bounds = (loop.lb, loop.ub, loop.step)
            writes = [slots[value] for value in loop.results]
            properties = {"operation": builtin.IntegerAttr(keys[0], builtin.i64)}
            for index, value in enumerate(initial):
                if isinstance(value.type, builtin.TensorType):
                    properties["owned_carry"] = builtin.IntegerAttr(index, builtin.i64)
            if legacy:
                step = ScheduleForOp.build(
                    operands=[*(scheduled[slots[value]] for value in bounds),
                              [scheduled[slots[value]] for value in initial],
                              [scheduled[slots[value]] for value in loop_captures]],
                    result_types=[[values[slot].type for slot in writes]],
                    properties=properties,
                    regions=[Region(_schedule_block(loop.body.block, (*loop.body.block.args, *loop_captures),
                                                    dispatches, conditionals, legacy=True, nested=True))],
                )
            else:
                external_values = tuple((value, scheduled[slots[value]]) for value in loop_captures)
                step = scf.ForOp(*(scheduled[slots[value]] for value in bounds),
                                 [scheduled[slots[value]] for value in initial],
                                 _schedule_block(loop.body.block, loop.body.block.args, dispatches,
                                                 conditionals, legacy=False, external=external_values, nested=True))
                step.attributes.update({OPERATION: properties["operation"],
                                        CAPTURES: _capture_slots(external_values, graph_slots)})
                if "owned_carry" in properties:
                    step.attributes[OWNED_CARRY] = properties["owned_carry"]
        elif len(keys) == 1 and (conditional := operations[keys[0]]) in conditionals:
            condition = conditional.operands[0]
            inputs = [values[slot] for slot in row["inputs"] if values[slot] is not condition]
            # Include the condition as a capture too when used inside the branch.
            if any(condition in nested.operands for region in conditional.regions for nested in region.walk()):
                inputs.insert(0, condition)
            writes = [slots[value] for value in conditional.results]
            result_types = [values[slot].type for slot in writes]
            operation = builtin.IntegerAttr(keys[0], builtin.i64)
            if legacy:
                step = ScheduleIfOp.create(
                    operands=[scheduled[slots[value]] for value in (condition, *inputs)],
                    result_types=result_types,
                    properties={"operation": operation},
                    regions=[Region(_schedule_block(region.blocks.first, inputs, dispatches, conditionals,
                                                    legacy=True, nested=True)) for region in conditional.regions],
                )
            else:
                external_values = tuple((value, scheduled[slots[value]]) for value in inputs)
                step = scf.IfOp(
                    scheduled[slots[condition]], result_types,
                    *[Region(_schedule_block(region.blocks.first, (), dispatches, conditionals, legacy=False,
                                             external=external_values, nested=True)) for region in conditional.regions],
                    attr_dict={OPERATION: operation, CAPTURES: _capture_slots(external_values, graph_slots)},
                )
        else:
            reads, writes = row["inputs"], row["outputs"]
            step = HostOp.create(
                operands=[scheduled[slot] for slot in reads],
                result_types=[values[slot].type for slot in writes],
                properties={"operations": builtin.DenseArrayBase.from_list(builtin.i64, keys)},
            )
        body.add_op(step)
        scheduled.update(zip(writes, step.results, strict=True))
        if graph_slots is not None:
            first = len(graph_slots)
            graph_slots.update((value, first + index) for index, value in enumerate(step.results))
    body.add_op(terminator.create(operands=[scheduled[slot] for slot in returns]))
    return body


def _capture_slots(external, graph_slots):
    return builtin.DenseArrayBase.from_list(builtin.i64, [graph_slots[value] for _, value in external])


def read(text: str, placed: builtin.ModuleOp, *, verified=False) -> ProgramSchedule:
    """Verify either schedule encoding against its payload and retain its original digest."""
    module = ir.parse(text, dialects=(get_dialect(),))
    try:
        module.verify()
    except VerifyException as exc:
        raise ValueError("invalid program schedule IR") from exc
    legacy = any(isinstance(op, (ScheduleIfOp, ScheduleForOp)) for op in module.walk())
    expected = _build(placed, verified=verified, legacy=legacy)
    if not ir.same_typed_graph(module, expected.module):
        raise ValueError("program schedule disagrees with placed source, ordered steps or SSA ports")
    return expected
