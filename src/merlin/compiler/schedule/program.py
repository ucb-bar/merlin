"""Schedule the standard MLIR host/device graph at its placed boundary.

Host regions are opaque, execute in program order and preserve their effects.
A device call completes with all its results in host storage. The schedule
only records residency eligibility until an OOT backend can prove realization.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.utils.exceptions import VerifyException

from merlin.common.digest import sha256_text
from merlin.compiler.dialects.schedule import DispatchOp, HostOp, ProgramOp, ScheduleReturnOp, get_dialect
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.runtime.graph import assemble_regions

FILENAME = "program-schedule.mlir"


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
        return tuple(op.callee.data for op in program.body.block.ops if isinstance(op, DispatchOp))

    def record(self) -> dict:
        program = self.module.body.block.first_op
        body = program.body.block
        indices = {value: index for index, value in enumerate(body.args)}
        steps, tiles = [], []
        lifetimes = [{"value": index, "type": str(value.type), "producer": None, "consumers": [], "return_ports": []}
                     for index, value in enumerate(body.args)]
        for step in tuple(body.ops)[:-1]:
            reads = [indices[value] for value in step.operands]
            first = len(indices)
            writes = list(range(first, first + len(step.results)))
            indices.update(zip(step.results, writes, strict=True))
            current = len(steps)
            for port, value in enumerate(reads):
                lifetimes[value]["consumers"].append([current, port])
            if isinstance(step, DispatchOp):
                placement = {"operation": step.operation.value.data, "callee": step.callee.data,
                             "unit": step.unit.data, "mapping": step.mapping.data,
                             "eligible_results": list(step.eligible_results.get_values()), "completion": "host"}
                if step.bound_tile.value.data:
                    tiles.append(len(steps))
            else:
                placement = {"operations": list(step.operations.get_values())}
            steps.append({"inputs": reads, "outputs": writes, **placement})
            for port, (index, result) in enumerate(zip(writes, step.results, strict=True)):
                lifetimes.append({"value": index, "type": str(result.type), "producer": [current, port],
                                  "consumers": [], "return_ports": []})
        returns = [indices[value] for value in body.last_op.operands]
        for port, value in enumerate(returns):
            lifetimes[value]["return_ports"].append(port)
        requests = [
            {key: value.value.data if isinstance(value, builtin.IntegerAttr) else value.data
             for key, value in request.data.items()}
            for request in program.residency_requests
        ]
        for request in requests:
            producer, consumer = (steps[tiles[request[port]]] for port in ("producer", "consumer"))
            value = producer["outputs"][0] if request["kind"] == "retain_rounded_partial" else producer["inputs"][1]
            request.update(
                producer_operation=producer["operation"], consumer_operation=consumer["operation"],
                value=value, fallback="host",
            )
        return {"schema": "merlin.program_schedule.v1", "entry": program.entry.data,
                "residency_requests": requests, "source_sha256": program.source_sha256.data, "sha256": self.sha256,
                "input_count": len(body.args), "steps": steps, "returns": returns, "values": lifetimes}


@dataclass(frozen=True)
class DispatchGroup:
    indices: tuple[int, ...]
    unit: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    omitted: tuple[int, ...]


def group(schedule: ProgramSchedule, indices: Sequence[int]) -> DispatchGroup:
    """Derive the ABI of a contiguous, connected same-target group.

    Keep every externally observed result in producer/port order. Unused
    results retain their ABI slots so grouping does not erase a declared result.
    """
    indices = tuple(indices)
    if (len(indices) < 2 or any(type(i) is not int for i in indices)
            or indices != tuple(range(indices[0], indices[0] + len(indices)))):
        raise ValueError("a dispatch group requires consecutive dispatch indices")
    plan = schedule.record()
    steps = plan["steps"]
    dispatches = [i for i, step in enumerate(steps) if "callee" in step]
    if indices[0] < 0 or indices[-1] >= len(dispatches):
        raise ValueError("dispatch group index is outside the program")
    selected = tuple(dispatches[index] for index in indices)
    if selected != tuple(range(selected[0], selected[0] + len(indices))):
        raise ValueError("a dispatch group cannot cross a host operation")
    members = [steps[index] for index in selected]
    unit = members[0]["unit"]
    if len({step["unit"] for step in members}) != 1:
        raise ValueError("a dispatch group requires one target")
    operations = {step["operation"] for step in members}
    if any(operations & {request["producer_operation"], request["consumer_operation"]}
           for request in plan["residency_requests"]):
        raise ValueError("a dispatch group cannot overlap a separately requested residency edge")
    if any(not step["outputs"] for step in members):
        raise ValueError("each grouped dispatch must produce a tensor result")
    produced = {value for step in members for value in step["outputs"]}
    selected_set = set(selected)
    if any(not produced.intersection(step["inputs"]) for step in members[1:]):
        raise ValueError("a dispatch group must follow connected SSA dependencies")
    private, exported = [], []
    for step in members:
        for value in step["outputs"]:
            lifetime = plan["values"][value]
            if (lifetime["consumers"] and not lifetime["return_ports"]
                    and all(consumer in selected_set for consumer, _ in lifetime["consumers"])):
                private.append(value)
            else:
                exported.append(value)
    inputs = tuple(value for step in members for value in step["inputs"] if value not in produced)
    return DispatchGroup(indices, unit, inputs, tuple(exported), tuple(private))


def _entry_graph(block, dispatches):
    operations = tuple(block.ops)
    if not operations or not isinstance(operations[-1], func.ReturnOp):
        raise ValueError("program schedule requires a standard entry return")
    values = [*block.args, *(value for op in operations[:-1] for value in op.results)]
    slots = {value: i for i, value in enumerate(values)}
    commands = []
    for index, op in enumerate(operations[:-1]):
        # Host regions retain control flow. Its captures, but not its internal
        # induction variables or intermediate SSA, belong to the entry graph.
        reads = [slots[value] for nested in op.walk() for value in nested.operands if value in slots]
        commands.append({"key": index, "reads": reads, "writes": [slots[value] for value in op.results],
                         "target": "device" if op in dispatches else "host"})
    returns = tuple(slots[value] for value in operations[-1].arguments)
    return operations, values, slots, returns, assemble_regions(commands, returns, inputs=range(len(block.args)))


def build(placed: builtin.ModuleOp, *, verified=False) -> ProgramSchedule:
    """Derive executable region order and boundary SSA values from placed IR."""
    if not verified:
        outlined.verify(placed)
    entry = ir.entry_function(placed)
    if len(entry.body.blocks) != 1:
        raise ValueError("program schedule requires a single entry block")
    block = entry.body.block
    dispatches = {row.call: row for row in outlined.dispatches(placed)}
    operations, values, slots, returns, regions = _entry_graph(block, dispatches)
    body = Block(arg_types=block.arg_types)
    scheduled = dict(enumerate(body.args))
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
        else:
            reads, writes = row["inputs"], row["outputs"]
            step = HostOp.create(
                operands=[scheduled[slot] for slot in reads],
                result_types=[values[slot].type for slot in writes],
                properties={"operations": builtin.DenseArrayBase.from_list(builtin.i64, keys)},
            )
        body.add_op(step)
        scheduled.update(zip(writes, step.results, strict=True))
    body.add_op(ScheduleReturnOp.create(operands=[scheduled[slot] for slot in returns]))
    program = ProgramOp.create(
        properties={"entry": entry.sym_name,
                    "source_sha256": builtin.StringAttr(sha256_text(ir.print_generic(placed))),
                    "residency_requests": placed.attributes.get(outlined.REUSE, builtin.ArrayAttr([]))},
        regions=[Region(body)],
    )
    result = builtin.ModuleOp([program])
    result.verify()
    return ProgramSchedule(result)


def read(text: str, placed: builtin.ModuleOp, *, verified=False) -> ProgramSchedule:
    """Verify a schedule's structure and bindings against its actual payload."""
    module = ir.parse(text, dialects=(get_dialect(),))
    try:
        module.verify()
    except VerifyException as exc:
        raise ValueError("invalid program schedule IR") from exc
    expected = build(placed, verified=verified)
    if not module.is_structurally_equivalent(expected.module):
        raise ValueError("program schedule disagrees with placed source, ordered steps or SSA ports")
    return expected
