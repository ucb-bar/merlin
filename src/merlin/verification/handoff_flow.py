"""Match ordered handoff events along reachable MLIR control-flow paths."""

from collections import deque
from collections.abc import Iterator
from graphlib import CycleError, TopologicalSorter

from xdsl.dialects import cf, scf
from xdsl.dialects.builtin import ModuleOp, UnregisteredOp
from xdsl.dialects.func import FuncOp
from xdsl.ir import Operation

Segment = tuple[Operation, ...]
State = tuple[Operation, Segment]
_BRANCHES = (cf.BranchOp, cf.ConditionalBranchOp, cf.SwitchOp)
_CONTROL = (*_BRANCHES, scf.IfOp, scf.ForOp, scf.YieldOp)


def op_name(op: Operation) -> str:
    """Read vendor operation names without loading a generated dialect."""
    return op.op_name.data if isinstance(op, UnregisteredOp) else op.name


def _next(op: Operation) -> tuple[Operation | None, ...]:
    """Include zero trips, both conditional arms, and loop backedges."""
    if isinstance(op, _BRANCHES):
        return tuple(b.first_op for b in op.successors)
    if isinstance(op, scf.IfOp):
        return tuple(first.first_op if (first := r.blocks.first) is not None else op.next_op for r in op.regions)
    if isinstance(op, scf.ForOp):
        return op.body.block.first_op, op.next_op
    if isinstance(op, scf.YieldOp):
        owner = op.parent_op()
        if isinstance(owner, scf.ForOp):
            return (owner,)
        if isinstance(owner, scf.IfOp):
            return (owner.next_op,)
        raise ValueError("unsupported handoff region terminator")
    if op.successors:
        raise ValueError(f"unknown control transfer {op_name(op)} in handoff function")
    return (op.next_op,)


def sequences(module: ModuleOp, expected: list[str], anchors: set[str]) -> Iterator[tuple[FuncOp, Segment]]:
    """Remember the exact pending prefix at each operation, including producer and wait identity."""
    required = {op for op in module.walk() if op_name(op) in anchors}
    covered: set[Operation] = set()
    idle_consumers: set[Operation] = set()
    for func in module.body.block.ops:
        if not isinstance(func, FuncOp) or not any(op in required for op in func.walk()):
            continue
        entry = func.body.blocks.first
        if entry is None or entry.first_op is None:
            continue
        work: deque[State] = deque([(entry.first_op, ())])
        seen: set[State] = set()
        pending: TopologicalSorter[State] = TopologicalSorter()
        while work:
            state = op, prefix = work.popleft()
            if state in seen:
                continue
            seen.add(state)
            if len(seen) > 65536:
                raise ValueError("handoff control-flow proof exceeded its state budget")
            name = op_name(op)
            if not isinstance(op, _CONTROL) and (prefix or op in required):
                want = expected[len(prefix)]
                if name != want or op.regions or op.successors:
                    raise ValueError(f"handoff order requires {want}, found {name}")
                prefix += (op,)
                if len(prefix) == len(expected):
                    covered.update(prefix)
                    yield func, prefix
                    prefix = ()
            elif name == expected[-1]:
                idle_consumers.add(op)
            for target in _next(op):
                if target is None:
                    if prefix:
                        raise ValueError("control-flow exit with an incomplete handoff")
                    continue
                successor = target, prefix
                if prefix:
                    pending.add(successor, state)
                work.append(successor)
        # Completed iterations can repeat. A cycle retaining outstanding work cannot prove completion.
        try:
            pending.prepare()
        except CycleError as error:
            raise ValueError("control-flow cycle can leave a handoff outstanding") from error
    if not required or required - covered:
        raise ValueError("unreachable or unsupported handoff operation")
    if covered & idle_consumers:
        raise ValueError("consumer reachable without a completed handoff")
