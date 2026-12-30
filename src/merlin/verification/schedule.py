"""Do a design's own commands compute a matrix product, a convolution, a sum or a pool?

The spec says which rows each command reads and writes. That makes it one of the loads, copies, products and stores of
:mod:`merlin.verification.products`, whose rule is proved in Lean, or of :mod:`merlin.verification.windows`. Nothing here
names a target, a memory or a field. What stays trusted is the spec, this translation, and that two loads which nothing
orders do not race for a row.

A unit whose software places the waits also needs a clock: :mod:`merlin.verification.slots`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod

from merlin.contracts.numerics.readout import scale_bits, scale_value
from merlin.verification import windows
from merlin.verification.command_stream import Abstained, Machine, Refuted
from merlin.verification.products import Copy, Load, Product, ProductError, Store, Zero, check_product

#: The most commands a schedule may issue here. A larger product is refused, never passed unchecked.
COMMAND_LIMIT = 4_000_000


class ScheduleError(ValueError):
    """The schedule breaks a declared limit or computes something else."""


@dataclass
class TransferProfile:
    """Logical tensor payloads in verified schedule replay, including repeated transfers."""

    tensors: dict[str, dict] = field(default_factory=dict)
    product_macs: int = 0

    def record(self, name: str, direction: str, size: int) -> None:
        row = self.tensors.setdefault(name, {"direction": direction, "transfers": 0, "bytes": 0})
        if row["direction"] != direction:
            raise ScheduleError(f"{name}: mixed input and output access in a single product")
        row["transfers"] += 1
        row["bytes"] += size


class Flat(Machine):
    """Turns each command into what it does to rows of the tensors, the last of which is the output. ``found`` holds that
    of the last command. A tensor counts as a matrix with rows as long as its last axis."""

    def __init__(self, design, tensors, profile=None, *, window_product=False):
        self.profile = profile
        self.window_product = window_product
        super().__init__(design)
        self.tensors, self.spaces, self.found, self.readouts = tensors, {}, [], set()

    def issue(self, at, command, this):
        self.found = []
        super().issue(at, command, this)

    def host(self, direction, place, format, rows, columns):
        """Which tensor a tile in host memory is part of, its first element, and how many elements apart its rows are."""
        size, pitch = self.host_row(direction, place, format, rows, columns)
        for which, tensor in enumerate(self.tensors):
            start, end = place.at - tensor["address"], prod(tensor["shape"]) * tensor["bytes"]
            if 0 <= start < end:
                pitch = pitch if rows > 1 else 0
                if size != tensor["bytes"] or start % size or pitch % size or start + (rows - 1) * pitch + columns * size > end:
                    raise Refuted(f"moves {rows} x {columns} elements at byte {start} of {tensor['name']}, which are no tile of it")
                if (direction == "store") != (which == len(self.tensors) - 1):
                    raise Refuted(f"{direction}s a tile of {tensor['name']}")
                if self.profile is not None:
                    self.profile.record(tensor["name"], direction, rows * columns * size)
                return which, start // size, pitch // size
        raise Refuted("moves bytes of no tensor")

    def tiles(self, which, first, step, rows):
        """These rows as tiles of the matrix: (the tile's first row here, its row and its column there, how many rows)."""
        width = self.tensors[which]["shape"][-1]
        if rows == 1 or step == width:
            return [(0, *divmod(first, width), rows)]
        return [(r, *divmod(first + r * step, width), 1) for r in range(rows)]

    def blocks(self, place, rows, columns):
        """The parts of a tile that memory rows hold: (first column, columns, memory, first row)."""
        if place.null or place.transposed:
            raise Abstained("a zero or transposed operand is not described as part of a matrix product")
        for column in range(0, columns, place.width):
            (first, _), (last, _) = place.cell(0, column), place.cell(rows - 1, column)
            if last - first != rows - 1:
                raise Abstained("the rows of a tile do not follow each other")
            yield column, min(place.width, columns - column), self.spaces.setdefault(place.name, len(self.spaces) + 1), first

    def used(self, place, rows, columns):
        """:meth:`blocks` that a command uses, after the loads that fill them."""
        for block in self.blocks(place, rows, columns):
            for row in range(block[3], block[3] + rows):
                self.landing.pop((place.name, row), None)
            yield block

    def move(self, op, sources, into):
        (source,) = sources
        if 0 in (source.rows, source.columns, into.rows, into.columns):
            raise Refuted("moves no rows or columns")
        rows, columns = into.rows or source.rows, into.columns or source.columns
        have = min(rows, source.rows or rows), min(columns, source.columns or columns)
        if not into.store:
            if have != (rows, columns):
                raise Refuted("stores more rows or columns than it reads")
            which, first, step = self.host("store", into, source.format, rows, columns)
            self.found += [Store(space, at + r, row, column, high, n) for c, n, space, at in self.used(source, rows, columns)
                           for r, row, column, high in self.tiles(which, first + c, step, rows)]
            return
        if not source.store:
            if source.null:
                if not self.window_product or into.accumulate or have != (rows, columns):
                    raise Abstained("expected a complete zero fill in a window product")
                self.host_row("load", source, into.format, rows, columns)
                for _, n, space, at in self.blocks(into, rows, columns):
                    if "load" in self.unordered:
                        for r in range(rows):
                            self.land(into.name, at + r, 0, ("zero", n))
                    self.found.append(windows.FillZero(space, at, rows, n))
                return
            (which, first, step), load = self.host("load", source, into.format, rows, columns), windows.Add if into.accumulate else Load
            for c, n, space, at in self.blocks(into, rows, columns):
                for r in range(rows if "load" in self.unordered else 0):
                    self.land(into.name, at + r, 0, "added" if into.accumulate else (which, first + r * step + c, n))
                self.found += [load(which, row, column, high, n, space, at + r) for r, row, column, high in self.tiles(which, first + c, step, rows)]
        else:
            if source.width != into.width:
                raise Abstained("a copy changes how many elements a row holds")
            parts = {c: (n, space, at) for c, n, space, at in self.used(source, *have)}
            for c, n, to, first in self.used(into, rows, columns):
                size, space, at = parts.get(c, (0, 0, 0))
                self.found += [Copy(space, at, to, first, have[0], size)] if size else []
                kept = have[0] if size else 0
                self.found += [Zero(to, first + kept, rows - kept, n)] if rows > kept else []

    def matmul(self, op, sources, into):
        lhs, rhs = sources
        rows, depth, columns = into.rows, lhs.columns, into.columns
        if 0 in (rows, depth, columns):
            raise Refuted("computes no rows or columns")
        if lhs.rows is not None and lhs.rows < rows:
            raise Refuted(f"has {rows} rows of sums for {lhs.rows} rows of its left operand")
        if self.profile is not None:
            self.profile.product_macs += rows * depth * columns
        left, right = list(self.used(lhs, rows, depth)), {c: rest for c, *rest in self.used(rhs, depth, columns)}
        for j, n, sums, first in self.used(into, rows, columns):
            if j not in right or right[j][0] < n:
                raise Abstained("rows of weights and of sums hold different numbers of columns")
            _, weights, at = right[j]
            self.found += [Product(space, row, weights, at + d, sums, first, rows, size, n, bool(into.accumulate) or d > 0)
                           for d, size, space, row in left]

    def elementwise(self, op, sources, into):
        raise Abstained(f"{op} is not part of a matrix product")

    undescribed = elementwise

    def rescale(self, op, sources, into):
        rows, bits, relu = sources
        if into.store:
            raise Abstained("a load changes the values")
        self.move(op, [rows], into)
        self.readouts |= {(store.host_col, store.cols, bits, bool(relu)) for store in self.found}

    def pool(self, op, sources, into):
        image, bits, relu, pixels = sources
        which, first, step = self.host("store", into, image.format, into.rows, image.columns)
        (_, columns, space, at), = self.used(image, image.rows, image.columns)
        width = self.tensors[which]["shape"][-1]
        self.found = [windows.Highest(space, tuple(at + pixel for pixel in window), *divmod(first + r * step, width), columns)
                      for r, window in pixels.materialized()]
        self.readouts |= {(store.host_col, columns, bits, bool(relu)) for store in self.found}


def _readout(readouts, width):
    """The scale and the ReLU of the stores that round. Each output column may have its own scale."""
    scales = {}
    for first, columns, bits, relu in readouts:
        for column in range(first, first + columns):
            if scales.setdefault(column % width, (bits, relu)) != (bits, relu):
                raise ScheduleError("a routine changes its scaled readout")
    bits, relus = [scales[column][0] for column in sorted(scales)], {relu for _, relu in scales.values()}
    if len(relus) > 1:
        raise ScheduleError("a routine changes its scaled readout")
    if not all(scale_value(each) >= 0 for each in {*bits} if True in relus):
        raise ScheduleError("ReLU requires a nonnegative scale")
    return {"scale_bits": bits[0] if len({*bits}) == 1 else bits, "relu": True in relus}


def check_schedule(design, stream, *tensors, window=(), offset=None, sum_relu=False, profile=None) -> dict:
    """The commands compute the last tensor from the others: each a name, an address, a shape and the bytes of one element.

    With three tensors and nothing else it is their product. A convolution gives its ``window``, and may have a bias as its
    third tensor. A sum of two tensors and a constant gives the ``offset`` and a row that repeats it, unless that is zero;
    a pool of one tensor gives a ``window`` and what its padding holds.

    The stream is that of :func:`merlin.verification.command_stream.check_matmul`, which also checks numbers but is far
    slower. Returns how many commands there are, without settings, and the readout when stores round.
    """
    flat = Flat(design, tensors, profile, window_product=bool(window) and offset is None)
    now, count, shapes = "the schedule", 0, [tuple(tensor["shape"]) for tensor in tensors]

    def commands():
        nonlocal now, count
        for at, command, fields in stream:
            now = f"command {at} {command}"
            flat.issue(at, command, fields)
            count += bool(flat.found) or flat.previous in flat.then
            yield from flat.found
        if flat.previous in flat.then:
            raise Refuted(f"nothing completes the last {flat.previous}")

    try:
        if offset is None and not window and len(shapes) == 3:
            (m, k), (depth, n), output = shapes
            if depth != k or output != (m, n):
                raise ScheduleError("the tensors are not those of one matrix product")
            check_product(m, k, n, ((op,) for op in commands()))
        else:
            problem = (windows.Contraction(shapes, window) if offset is None else windows.Pool(shapes, window) if window
                       else windows.Sum(shapes, offset))
            windows.check(problem, shapes, commands())
    except (Refuted, Abstained) as error:
        raise ScheduleError(str(error)) from None
    except ProductError as error:
        names = ", ".join(f"{number} is {name}" for name, number in flat.spaces.items())
        raise ScheduleError(f"{now}: {error} (memory {names})") from None
    readout = {"readout": _readout(flat.readouts, shapes[-1][-1])} if flat.readouts else {}
    if sum_relu and (offset is None or window):
        raise ScheduleError("only a byte sum may request a rectified sum readout")
    if offset is not None and readout != {"readout": {"scale_bits": scale_bits(1.0), "relu": sum_relu}}:
        raise ScheduleError("a sum or a pool must keep its declared gain and activation")
    return {"commands": count, **(readout if offset is None else {})}
