"""Plan host scratch offsets from checked bufferized MLIR uses."""

from xdsl.dialects import func, memref
from xdsl.dialects.linalg.ops import CopyOp, GenericOp

from .device_calls import HOST_TEMPORARY_ALIGNMENT


_ALIASES = (memref.CastOp, memref.CollapseShapeOp, memref.ExpandShapeOp, memref.SubviewOp)
_ACCESSES = (CopyOp, memref.CopyOp, memref.LoadOp, memref.StoreOp, memref.DimOp, memref.RankOp)


def _align(offset):
    alignment = HOST_TEMPORARY_ALIGNMENT
    return (offset + alignment - 1) // alignment * alignment


def _lifetime(allocation, positions):
    """Inclusive entry-block lifetime, or None when a use can forward the address."""
    first = last = positions[allocation]
    pending = [allocation.memref]
    seen = set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        for use in value.uses:
            op = use.operation
            if op not in positions:
                return None
            last = max(last, positions[op])
            # These operations preserve the identity of the same allocation.
            # Reinterpret casts, raw addresses and returns are excluded. A native call
            # is synchronous, so one that returns nothing has finished with its buffers.
            if isinstance(op, _ALIASES) and use.index == 0:
                pending.extend(op.results)
            elif isinstance(op, _ACCESSES) and not (isinstance(op, memref.StoreOp) and use.index == 0):
                continue
            elif isinstance(op, func.CallOp) and not op.results:
                continue
            elif not (isinstance(op, GenericOp) and not op.results and op.library_call is None):
                return None
    return first, last


def allocate(block, allocations, *, reuse=False):
    """Return offsets and arena size. Operations at a shared endpoint interfere."""
    sequential, size = {}, 0
    for op, nbytes in allocations:
        sequential[op] = _align(size)
        size = sequential[op] + nbytes
    if not reuse:
        return sequential, size

    positions = {op: index for index, op in enumerate(block.ops)}
    reusable, offsets, pinned_end = [], {}, 0
    for op, nbytes in allocations:
        if (lifetime := _lifetime(op, positions)) is not None:
            reusable.append((op, nbytes, *lifetime))
        else:
            offsets[op] = _align(pinned_end)
            pinned_end = offsets[op] + nbytes

    peak = pinned_end
    active = []
    for op, nbytes, first, last in reusable:
        active = [item for item in active if item[2] >= first]
        offset = _align(pinned_end)
        for start, end, _ in sorted(active):
            if offset + nbytes <= start:
                break
            offset = max(offset, _align(end))
        end = offset + nbytes
        offsets[op] = offset
        active.append((offset, end, last))
        peak = max(peak, end)
    return (offsets, peak) if peak <= size else (sequential, size)
