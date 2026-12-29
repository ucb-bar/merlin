"""Split transfers into command rows their data mover accepts.

Input and output are MLIR with ``memref.dma_start`` and ``memref.dma_wait``: one start is one
contiguous command row. A row longer than the mover's limit becomes several rows over the same
bytes, each with its own completion tag, and the original wait becomes one wait per row.

    before                              after, for a mover that takes 64 B
    dma_start %a[0], %tile[0], 112      dma_start %a[0],  %tile[0],  64  tag %t0
    dma_wait  %tag, 112                 dma_start %a[64], %tile[64], 48  tag %t1
                                        dma_wait  %t0, 64
                                        dma_wait  %t1, 48

:func:`split_rows` plans and :func:`check_rows` judges. The checker never sees the plan: it
replays both programs with the DMA ownership verifier, then requires the same bytes, the same
accesses in the same order, the same remaining program, and a legal command for every row.
Operations of a target's own dialect may stand between the transfers. They are opaque: each
counts as an access to all of every buffer it names.

Memory space 0 is the host and space ``n`` is the ``n``-th memory the design declares. Host
addresses are checked relative to their buffer, so a host buffer must start on a multiple of the
mover's ``address_multiple``; :func:`check_rows` returns that premise with its report.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lcm

from xdsl.dialects import arith, builtin, memref
from xdsl.ir import OpResult
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.schedule import dma
from merlin.compiler.target.common.transfers import TransferBounds, TransferBoundsError, resolve_transfer_bounds

_INDEX = builtin.IndexType()
_START, _WAIT = "memref.dma_start", "memref.dma_wait"


@dataclass(frozen=True)
class Movement:
    """One data mover as a row schedule sees it, resolved from hardware facts by :func:`resolve`."""

    load: TransferBounds
    store: TransferBounds
    local_rows: tuple[int, ...]  # bytes of one row of memory space 1, 2, ...
    channels: int | None = None  # transfers software may have in flight; None when hardware tracks them

    def limit(self, source_space, destination_space):
        """``(bounds, local row bytes)`` of a transfer between two memory spaces."""
        if (source_space == 0) == (destination_space == 0):
            raise TransferBoundsError("a command row moves between the host (space 0) and one local memory")
        space = source_space or destination_space
        if not 0 < space <= len(self.local_rows):
            raise TransferBoundsError(f"memory space {space} is not one of the {len(self.local_rows)} declared memories")
        return self.load if source_space == 0 else self.store, self.local_rows[space - 1]


def resolve(design) -> Movement:
    """The movement facts of ``design``; a design with no mover, or several to choose from, is refused."""
    from merlin.contracts.hardware import facts as hardware_facts

    facts = hardware_facts.derive(design).document
    movers = facts["facts"].get("transfers", {})
    if len(movers) != 1:
        raise TransferBoundsError(f"row splitting needs one data mover; the design states {sorted(movers) or 'none'}")
    (name, mover), = movers.items()
    rows = tuple(design.memory(memory)["row_bytes"] for memory in design.software["memories"])
    return Movement(*(resolve_transfer_bounds(facts, name, direction) for direction in ("load", "store")),
                    rows, mover.get("channels"))


def plan_rows(bounds: TransferBounds, row_bytes: int, *, unit: int = 1) -> tuple[tuple[int, int], ...]:
    """``((start, size), ...)`` in bytes covering one row with the fewest legal commands.

    A row that fits stays whole. Otherwise every command but the last has the largest size that
    keeps the next start legal, so it is a multiple of the mover's size and address units and of
    ``unit`` (a local row, an element). A row whose length is not a whole number of size units has
    no legal cover: the program must pad it first.
    """
    if row_bytes <= bounds.max_row_bytes:
        return ((0, bounds.check_row(row_bytes)),)
    step = lcm(bounds.size_multiple, bounds.address_multiple, unit)
    step *= bounds.max_row_bytes // step
    if not step:
        raise TransferBoundsError(f"no {bounds.direction} command within {bounds.max_row_bytes} B leaves the next "
                                  f"start on a legal address")
    return tuple((start, bounds.check_row(min(step, row_bytes - start))) for start in range(0, row_bytes, step))


# ---- the pass --------------------------------------------------------------------------------------


def split_on(text: str, movement: Movement, *, max_operations: int = 1_000_000) -> str:
    """``text`` with every transfer row legal for ``movement``; an unsupported program is refused."""
    module = dma.parse_native_dma(text)
    # Issue every row before the first wait when the channels allow it, else complete each in turn.
    window = movement.channels
    after = _split(module.clone(), movement, window)
    if window is not None and _replay(after, max_operations)["peak_pending"] > window:
        after = _split(module.clone(), movement, 1)
    result = ir.print_generic(after)
    check_on(text, result, movement, max_operations=max_operations)
    return result


def _constant(value):
    owner = value.owner
    if isinstance(owner, arith.ConstantOp) and isinstance(owner.value, builtin.IntegerAttr):
        return owner.value.value.data
    return None


def _split(module, movement, window):
    sites = {op: dma._dma_operands(op) for op in module.walk() if ir.op_name(op) in (_START, _WAIT)}
    rows = {}  # start or wait -> element offsets and counts of the rows of its transfer
    for op, (source, destination, _, count) in sites.items():
        elements = _constant(count)
        if elements is None:
            raise TransferBoundsError("row splitting needs a constant transfer length")
        if source is not None:
            bounds, local = movement.limit(dma._space(source[0]), dma._space(destination[0]))
            width = source[0].type.element_type.bitwidth // 8
            rows[op] = tuple((start // width, size // width)
                             for start, size in plan_rows(bounds, elements * width, unit=lcm(local, width)))
    for op, (source, _, tag, _) in sites.items():
        if source is None:
            rows[op] = _awaited(op, tag[0], sites, rows)
    for tag in {row[2][0]: None for row in sites.values()}:
        operations = [op for op, row in sites.items() if row[2][0] is tag]
        if any(len(rows[op]) > 1 for op in operations):
            _split_tag(tag, operations, rows, sites, window)
    module.verify()
    return module


def _awaited(wait, tag, sites, rows):
    """The rows of the transfer ``wait`` completes: the last start on its tag before it in its block.

    Loads and stores may split differently, so one tag can stand for transfers with different rows.
    """
    starts = [op for op, row in sites.items() if row[0] is not None and row[2][0] is tag]
    before = [op for op in starts if op.parent is wait.parent and op.is_before_in_block(wait)]
    if before:
        return rows[before[-1]]
    if len(found := {rows[op] for op in starts}) != 1:
        raise TransferBoundsError("a wait outside its transfer's block may complete transfers of different rows")
    return found.pop()


def _split_tag(tag, operations, rows, sites, window):
    if not isinstance(tag, OpResult) or not isinstance(tag.owner, memref.AllocOp):
        raise TransferBoundsError("row splitting needs a completion tag the program allocates")
    tags = [tag]
    for _ in range(1, max(len(rows[op]) for op in operations)):
        copy = tag.owner.clone()
        Rewriter.insert_op(copy, InsertPoint.after(tags[-1].owner))
        tags.append(copy.memref)
    for use in tuple(tag.uses):
        if isinstance(use.operation, memref.DeallocOp):
            Rewriter.insert_op([memref.DeallocOp.get(extra) for extra in tags[1:]], InsertPoint.after(use.operation))
    for op in operations:
        Rewriter.replace_op(op, _rows(op, sites[op], rows[op], tags, window), [])


def _rows(op, operands, chunks, tags, window):
    """The commands of one start, or the waits still owed at its original wait."""
    source, destination, (_, tag_indices), _ = operands
    window = len(chunks) if window is None else min(window, len(chunks))
    new, constants = [], {}

    def index(value):
        if value not in constants:
            constants[value] = arith.ConstantOp.from_int_and_width(value, _INDEX)
            new.append(constants[value])
        return constants[value].result

    def wait(row):
        new.append(_effect(_WAIT, op, (tags[row], *tag_indices, index(chunks[row][1]))))

    if source is None:
        for row in range(len(chunks) - window, len(chunks)):
            wait(row)
        return new
    for row, (offset, elements) in enumerate(chunks):
        if row >= window:
            wait(row - window)
        ends = [operand for buffer, indices in (source, destination)
                for operand in (buffer, *_advance(buffer, indices, offset, new, index))]
        new.append(_effect(_START, op, (*ends, index(elements), tags[row], *tag_indices)))
    return new


def _effect(name, like, operands):
    return builtin.UnregisteredOp.with_name(name).create(operands=operands, attributes=dict(like.attributes))


def _advance(buffer, indices, offset, new, index):
    """``indices`` moved ``offset`` elements along the row-major buffer."""
    result = list(indices)
    shape = buffer.type.get_shape()
    for axis in reversed(range(len(result))):
        if not offset:
            break
        known, inner = _constant(result[axis]), offset
        if axis:  # carry whole rows outwards; a start inside its row stays checkable either way
            offset, inner = divmod(offset + (known or 0), shape[axis])
            inner -= known or 0
        if inner:
            if known is not None:
                result[axis] = index(known + inner)
            else:
                total = arith.AddiOp(result[axis], index(inner))
                new.append(total)
                result[axis] = total.result
    return result


# ---- the checker -----------------------------------------------------------------------------------


def check_on(before: str, after: str, movement: Movement, *, max_operations: int = 1_000_000) -> dict:
    """Judge ``after`` against ``before`` and ``movement`` alone; raise :class:`ValueError` on a refusal.

    Accepts exactly when ``after`` issues only legal command rows and moves the bytes of ``before``
    in the same order between the same other operations.
    """
    source, result = (dma.parse_native_dma(text) for text in (before, after))
    want, got = _replay(source, max_operations), _replay(result, max_operations)
    if movement.channels is not None and got["peak_pending"] > movement.channels:
        raise TransferBoundsError(f"{got['peak_pending']} transfers in flight need more than the "
                                  f"{movement.channels} channels the mover has")
    if not _remainder(source).is_structurally_equivalent(_remainder(result)):
        raise ValueError("the program around the transfers changed")
    want_accesses, want_shapes = _accesses(want)
    accesses, shapes = _accesses(got)
    if want_shapes != shapes:
        raise ValueError("the buffers changed")
    rows, cursor = 0, iter(accesses)
    for read, write, start in want_accesses:
        actual = next(cursor, None)
        if not start:
            if actual != (read, write, start):
                raise ValueError("a memory access was reordered across a transfer")
            continue
        commands = []
        while True:
            if actual is None or not actual[2]:
                raise ValueError(f"a transfer of {read[2] - read[1]} B is not fully covered by its rows")
            commands.append((actual[0][1] - read[1], actual[0][2] - actual[0][1]))
            if (actual[0][0], actual[1][0]) != (read[0], write[0]) or actual[1][1] - write[1] != commands[-1][0]:
                raise ValueError("a row moves bytes its transfer does not")
            if sum(size for _, size in commands) >= read[2] - read[1]:
                break
            actual = next(cursor, None)
        load = not shapes[read[0]][2]
        bounds, local = movement.limit(shapes[read[0]][2], shapes[write[0]][2])
        host, inside = (read, write) if load else (write, read)
        if problem := row_problem(bounds, local, host[1], inside[1], read[2] - read[1], commands):
            raise TransferBoundsError(problem)
        rows += len(commands)
    if next(cursor, None) is not None:
        raise ValueError("the program gained a memory access")
    return {"transfers": want["transfers"], "rows": rows, "peak_pending": got["peak_pending"],
            "premises": ["caller buffers do not overlap",
                         "operations of other dialects access only the buffers they name",
                         f"host buffers start on multiples of {movement.load.address_multiple} B (load) and "
                         f"{movement.store.address_multiple} B (store)"]}


def row_problem(bounds, local, host, inside, row_bytes, commands) -> str:
    """Why ``commands`` ((start, size) in bytes) are not a legal cover of one row, or "".

    ``host`` and ``inside`` are the row's first bytes in host and local storage. This rule
    is proved sound for every mover in ``rows.lean`` beside this file.
    """
    position = 0
    for start, size in commands:
        if start != position:
            return f"a row starts at byte {start} where byte {position} is next"
        if not 0 < size <= bounds.max_row_bytes:
            return f"{bounds.direction} row of {size} B exceeds the {bounds.mover} bound of {bounds.max_row_bytes} B"
        if size % bounds.size_multiple:
            return f"{bounds.direction} row of {size} B is not a multiple of {bounds.size_multiple} B"
        if (host + start) % bounds.address_multiple:
            return f"{bounds.direction} row at host byte {host + start} is not aligned to {bounds.address_multiple} B"
        if (inside + start) % local:
            return f"{bounds.direction} row at local byte {inside + start} is not the start of a {local} B local row"
        position += size
    return "" if position == row_bytes else f"rows cover {position} of {row_bytes} B"


def _replay(module, max_operations):
    """The DMA verifier's account of the one function that moves data; the rest is compared as text."""
    module = module.clone()
    moving = [op for op in module.ops if any(ir.op_name(inner) == _START for inner in op.walk())]
    if len(moving) != 1:
        raise ValueError(f"row splitting needs one function that moves data, found {len(moving)}")
    for op in tuple(module.ops):
        if op is not moving[0]:
            Rewriter.erase_op(op, safe_erase=False)
    return dma.verify(module, external_buffers_disjoint=True, max_operations=max_operations,
                      record_accesses=True, opaque=True)


def _accesses(proof):
    """Accesses as plain spans, and the buffers they name, with completion tags left out of both."""
    tags = {event["tag"]["buffer"] for event in proof["events"]}
    kept = [row for row in proof["buffers"] if row["buffer"] not in tags]
    number = {row["buffer"]: position for position, row in enumerate(kept)}

    def plain(span):
        return None if span is None else (number[span.buffer], span.first_byte, span.end_byte)

    return ([(plain(read), plain(write), tag is not None) for read, write, tag in proof["accesses"]],
            [(row["shape"], row["element_bytes"], row["memory_space"], row["caller"]) for row in kept])


def _remainder(module):
    """The program without its transfers, their tags and the index arithmetic only they used."""
    module = module.clone()
    tags = set()
    for op in tuple(module.walk()):
        if ir.op_name(op) in (_START, _WAIT):
            tags.add(dma._dma_operands(op)[2][0])
            Rewriter.erase_op(op)
    for tag in tags:
        for use in tuple(tag.uses):
            Rewriter.erase_op(use.operation)
        Rewriter.erase_op(tag.owner)
    changed = True
    while changed:
        dead = [op for op in module.walk() if isinstance(op, dma._INDEX_OPS) and not any(r.uses for r in op.results)]
        for op in dead:
            Rewriter.erase_op(op)
        changed = bool(dead)
    return module


# ---- catalog entry ---------------------------------------------------------------------------------


def split_rows(text: str, design) -> str:
    """``move.split_rows`` for ``design``."""
    return split_on(text, resolve(design))


def check_rows(before: str, after: str, design) -> dict:
    """The checker of ``move.split_rows`` for ``design``."""
    return check_on(before, after, resolve(design))


__all__ = ["Movement", "check_on", "check_rows", "plan_rows", "resolve", "row_problem", "split_on", "split_rows"]
