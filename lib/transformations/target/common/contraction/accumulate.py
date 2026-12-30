"""Tile a matrix product and keep its partial sums in the unit across K.

Input and output are tensor MLIR. A static ``linalg.generic`` with one reduction becomes a product
per tile. The products of one output tile chain through ``outs``, so the running sum never leaves
the unit until its last K step:

    before                          after, 32 of 64 K per step and two sums live at once
    %r = generic(%a, %b)            %p0 = generic(%a[0,0], %b0) outs(%zero[0])     start
           outs(%zero)              %p1 = generic(%a[1,0], %b0) outs(%zero[1])     same weights
                                    %q0 = generic(%a[0,1], %b1) outs(%p0)          continue
                                    %q1 = generic(%a[1,1], %b1) outs(%p1)
                                    %r0 = insert_slice %q0 into %zero              readout
                                    %r  = insert_slice %q1 into %r0

The body is copied, never interpreted, so the pass serves every number format. K steps stay in
source order because rounding and saturating sums depend on it.

:func:`accumulate` plans and :func:`check_accumulation` judges. The checker replays the output:
which box of the iteration space each product covers, which sums are live, and that each output
element is the source's fold over all of K. It knows nothing of the plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import copysign

from xdsl.dialects import linalg, tensor
from xdsl.dialects.builtin import TensorType
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.semantic.panels import panel_choices

#: Optional attribute of a contraction naming the design mapping it was placed on.
MAPPING = "merlin.mapping"


class AccumulationError(ValueError):
    """The unit cannot hold the partial sums a schedule asks of it."""


@dataclass(frozen=True)
class Accumulator:
    """One mapping's tile and partial-sum facts; None is unknown, and unknown is refused."""

    mapping: str
    tile: tuple[int, int, int]  # m, n, k
    live_tiles: int | None
    continues: bool | None
    seedable: bool | None

    def known(self) -> Accumulator:
        for field in ("live_tiles", "continues", "seedable"):
            if getattr(self, field) is None:
                raise AccumulationError(f"mappings.{self.mapping}.partials.{field} is unknown")
        return self


def resolve(design) -> tuple[Accumulator, ...]:
    """Every mapping of ``design`` with its partial-sum facts."""
    from merlin.contracts.hardware import facts as hardware_facts

    mappings = hardware_facts.derive(design).facts["mappings"]
    result = []
    for name, facts in mappings.items():
        partials = facts.get("partials", {})
        flags = (None if (value := partials.get(field)) is None else bool(value) for field in ("continues", "seedable"))
        result.append(Accumulator(name, tuple(facts["tile"][d] for d in "mnk"), partials.get("live_tiles"), *flags))
    return tuple(result)


def _unit(op, units):
    name = op.attributes.get(MAPPING)
    if name is None and len(units) == 1:
        return units[0]
    found = [unit for unit in units if name is not None and unit.mapping == name.data]
    if not found:
        raise AccumulationError(f"a contraction names its mapping in {MAPPING}; the design has "
                                f"{[unit.mapping for unit in units]}")
    return found[0]


# ---- the shape both sides read ---------------------------------------------------------------------


@dataclass(frozen=True)
class _Product:
    """A static two-operand product: each operand's loop per axis, and the loop extents."""

    axes: tuple[tuple[int, ...], ...]  # lhs, rhs, out
    extents: tuple[int, ...]
    m: int
    n: int
    k: int

    def limits(self, tile):
        return {self.m: tile[0], self.n: tile[1], self.k: tile[2]}


def _product(op) -> _Product | None:
    """The loops of a rank-2 matrix product in any operand orientation, or None."""
    if not isinstance(op, linalg.ops.GenericOp) or len(op.inputs) != 2 or len(op.outputs) != 1 or len(op.results) != 1:
        return None
    kinds = [kind.data for kind in op.iterator_types.data]
    if sorted(kinds, key=str) != sorted([IteratorType.PARALLEL] * 2 + [IteratorType.REDUCTION], key=str):
        return None
    axes, extents = [], [0] * 3
    for value, attribute in zip((*op.inputs, *op.outputs), op.indexing_maps.data, strict=True):
        dims = [getattr(result, "position", None) for result in attribute.data.results]
        if (not isinstance(value.type, TensorType) or None in dims or len(set(dims)) != 2 or len(dims) != 2
                or min(value.type.get_shape()) < 1):
            return None
        for dim, extent in zip(dims, value.type.get_shape(), strict=True):
            if extents[dim] not in (0, extent):
                return None
            extents[dim] = extent
        axes.append(tuple(dims))
    lhs, rhs, out = map(set, axes)
    m, n, k = lhs & out, rhs & out, lhs & rhs
    if any(len(dims) != 1 for dims in (m, n, k)) or kinds[min(k)] != IteratorType.REDUCTION:
        return None
    if any(ir.op_name(inner) == "linalg.index" for inner in op.body.walk()):
        return None  # the body reads its position, which tiling moves
    return _Product(tuple(axes), tuple(extents), min(m), min(n), min(k))


def _zero(value) -> bool:
    """Whether ``value`` is a tensor of positive zeros, the sum an empty accumulator holds."""
    if not ir.is_zero_splat(value):
        return False
    literal = value.owner.operands[0].owner.properties["value"].value.data
    return copysign(1, literal) > 0


# ---- the pass --------------------------------------------------------------------------------------


def accumulate_on(text: str, units: tuple[Accumulator, ...]) -> str:
    """Tile every product larger than its unit's tile; the result is checked before it is returned."""
    module = ir.parse(text)
    for op in tuple(module.walk()):
        product = _product(op)
        if product is None:
            continue
        unit = _unit(op, units)
        limits = product.limits(unit.tile)
        if any(product.extents[dim] > size for dim, size in limits.items()):
            _tile(op, product, unit, limits)
    module.verify()
    result = ir.print_generic(module)
    check_on(text, result, units)
    return result


def _tile(op, product, unit, limits):
    unit = unit.known()

    def steps(dim):
        return [(start, min(limits[dim], product.extents[dim] - start))
                for start in range(0, product.extents[dim], limits[dim])]

    new = []

    def cut(index, box):
        value, axes = (*op.inputs, *op.outputs)[index], product.axes[index]
        new.append(tensor.ExtractSliceOp.from_static_parameters(
            value, [box[dim][0] for dim in axes], [box[dim][1] for dim in axes]))
        return new[-1].result

    rows, columns = steps(product.m), steps(product.n)
    panel = panel_choices(product.extents[product.m], product.extents[product.n], unit.tile, unit.live_tiles)[0]
    result = op.outputs[0]
    for group_m, group_n in panel.groups(len(rows), len(columns)):
        sums = {}
        for k in steps(product.k):
            # Each input slice is one SSA value shared by every use in the rectangle.
            inputs = {i: cut(0, {product.m: rows[i], product.k: k}) for i in group_m}
            for j in group_n:
                weights = cut(1, {product.n: columns[j], product.k: k})
                for i in group_m:
                    partial = sums.get((i, j))
                    if partial is None:
                        partial = cut(2, {product.m: rows[i], product.n: columns[j]})
                    tile = linalg.ops.GenericOp(
                        [inputs[i], weights], [partial], op.body.clone(), op.indexing_maps, op.iterator_types,
                        [partial.type])
                    tile.attributes.update(op.attributes)
                    new.append(tile)
                    sums[i, j] = tile.results[0]
        for (i, j), value in sums.items():
            box, axes = {product.m: rows[i], product.n: columns[j]}, product.axes[2]
            new.append(tensor.InsertSliceOp.from_static_parameters(
                value, result, [box[dim][0] for dim in axes], [box[dim][1] for dim in axes]))
            result = new[-1].result
    Rewriter.replace_op(op, new, [result])


# ---- the checker -----------------------------------------------------------------------------------


@dataclass
class _Sum:
    """A running sum in the unit: its output box and the K it has covered so far."""

    box: tuple[tuple[int, int], ...]
    through: int = 0


def check_on(before: str, after: str, units: tuple[Accumulator, ...]) -> dict:
    """Judge ``after`` against ``before`` and the units' facts; raise :class:`ValueError` on a refusal.

    Accepts when the programs match operation by operation, except that a product of ``before`` may
    be replaced in place by tile products that compute it within the unit's storage.
    """
    source, result = ir.parse(before), ir.parse(after)
    source.verify()
    result.verify()
    report = {"tiled": 0, "products": 0, "peak_live": 0}
    if source.attributes != result.attributes or source.properties != result.properties:
        raise ValueError("the program around the products changed")
    _match_regions(source, result, {}, units, report)
    return report


def _match_regions(want, got, known, units, report):
    if len(want.regions) != len(got.regions):
        raise ValueError(f"{ir.op_name(want)} changed its regions")
    for left, right in zip(want.regions, got.regions):
        if len(left.blocks) != len(right.blocks):
            raise ValueError(f"{ir.op_name(want)} changed its blocks")
        known.update(zip(left.blocks, right.blocks))
        for a, b in zip(left.blocks, right.blocks):
            if a.arg_types != b.arg_types:
                raise ValueError(f"{ir.op_name(want)} changed its block arguments")
            known.update(zip(a.args, b.args))
        for a, b in zip(left.blocks, right.blocks):
            _match_block(a, b, known, units, report)


def _match_block(want, got, known, units, report):
    rest = iter(tuple(got.ops))
    actual = next(rest, None)
    for op in want.ops:
        if actual is None:
            raise ValueError(f"{ir.op_name(op)} is missing")
        trial = dict(known)
        if op.is_structurally_equivalent(actual, trial) and op.result_types == actual.result_types:
            known.update(trial)
        elif (product := _product(op)) is not None:
            known[op.results[0]] = _replay(op, product, _unit(op, units), actual, rest, known, report)
        elif op.regions and _same_header(op, actual, known):
            _match_regions(op, actual, known, units, report)
            known.update(zip(op.results, actual.results))
        else:
            raise ValueError(f"{ir.op_name(op)} does not match {ir.op_name(actual)} in the output")
        actual = next(rest, None)
    if actual is not None:
        raise ValueError(f"the output gained {ir.op_name(actual)}")


def _same_header(op, actual, known):
    return (op.name == actual.name and op.attributes == actual.attributes and op.properties == actual.properties
            and op.result_types == actual.result_types and len(op.operands) == len(actual.operands)
            and all(known.get(a) is b for a, b in zip(op.operands, actual.operands)))


def _box(op, what):
    """The static unit-stride rectangle of a slice."""
    if len(op.operands) != (1 if what == "source" else 2) or set(op.static_strides.get_values()) - {1}:
        raise ValueError("a tile slice needs static offsets, static sizes and unit strides")
    return tuple(zip(op.static_offsets.get_values(), op.static_sizes.get_values(), strict=True))


def _replay(op, product, unit, actual, rest, known, report):
    """Replay the tile products standing for ``op`` and return the value that equals its result."""
    unit = unit.known()
    operands = [known[value] for value in (*op.inputs, *op.outputs)]
    limits, depth = product.limits(unit.tile), product.extents[product.k]
    slices, sums = {}, {}  # value -> (operand index, box); value -> _Sum still held by the unit
    assembled, covered, peak = operands[2], [], 0
    total = product.extents[product.m] * product.extents[product.n]
    report["tiled"] += 1
    while True:
        if actual is None:
            raise ValueError("the tiles do not cover the whole product")
        if isinstance(actual, tensor.ExtractSliceOp):
            index = next((i for i, value in enumerate(operands) if value is actual.source), None)
            if index is None:
                raise ValueError("a tile reads something other than the product's operands")
            # One value can be both operands; remember the source and settle the role at its use.
            slices[actual.result] = (actual.source, _box(actual, "source"))
        elif isinstance(actual, linalg.ops.GenericOp):
            _step(op, product, unit, limits, actual, operands, slices, sums)
            peak = max(peak, len(sums))
            if peak > unit.live_tiles:
                raise AccumulationError(f"{peak} partial sums are live and {unit.mapping} holds {unit.live_tiles}")
            report["products"] += 1
        elif isinstance(actual, tensor.InsertSliceOp):
            if (done := sums.pop(actual.source, None)) is None:
                raise ValueError("a tile writes back a value that is not a running sum of the unit")
            if done.through != depth:
                raise ValueError(f"an output tile is read out after {done.through} of {depth} K")
            box = _box(actual, "dest")
            if actual.dest is not assembled or box != done.box:
                raise ValueError("an output tile is written to the wrong place")
            if any(all(a < c + d and c < a + b for (a, b), (c, d) in zip(box, other)) for other in covered):
                raise ValueError("an output tile is written twice")
            covered.append(box)
            assembled = actual.result
            if sum(rows * columns for (_, rows), (_, columns) in covered) == total:
                if sums:
                    raise ValueError("a partial sum is never read out")
                report["peak_live"] = max(report["peak_live"], peak)
                return assembled
        else:
            raise ValueError(f"{ir.op_name(actual)} stands inside a tiled product")
        actual = next(rest, None)


def _step(op, product, unit, limits, tile, operands, slices, sums):
    """One tile product: the same arithmetic on matching boxes, starting or continuing a sum."""
    if (tile.indexing_maps != op.indexing_maps or tile.iterator_types != op.iterator_types
            or tile.attributes != op.attributes or len(tile.inputs) != 2 or len(tile.outputs) != 1
            or not op.body.is_structurally_equivalent(tile.body)):
        raise ValueError("a tile computes something other than the product")
    ranges = {}

    def agree(index, box):
        for dim, extent in zip(product.axes[index], box, strict=True):
            if ranges.setdefault(dim, extent) != extent:
                raise ValueError("the operand tiles of a product do not line up")

    for index, value in enumerate(tile.inputs):
        source, box = slices.get(value, (None, ()))
        if source is not operands[index]:
            raise ValueError("a tile reads the wrong operand")
        agree(index, box)
    partial = tile.outputs[0]
    first = slices.get(partial)
    if first is None:
        if (held := sums.pop(partial, None)) is None:
            raise ValueError("a tile continues a sum the unit no longer holds")
        if not unit.continues:
            raise AccumulationError(f"{unit.mapping} cannot add to a partial sum it holds")
    else:
        if first[0] is not operands[2]:
            raise ValueError("a sum starts from something other than the product's initial value")
        if not _zero(op.outputs[0]) and not unit.seedable:
            raise AccumulationError(f"{unit.mapping} cannot load an initial value into its partial sums")
        held = _Sum(first[1])
    agree(2, held.box)
    start, size = ranges[product.k]
    if start != held.through:
        raise ValueError(f"a tile adds K from {start} to a sum that holds K below {held.through}")
    for dim, (offset, extent) in ranges.items():
        if offset < 0 or extent < 1 or offset + extent > product.extents[dim]:
            raise AccumulationError("tile lies outside the original product")
        if extent > limits[dim]:
            raise AccumulationError(f"a tile of {extent} exceeds the {limits[dim]} that {unit.mapping} takes")
    sums[tile.results[0]] = _Sum(held.box, start + size)


# ---- catalog entry ---------------------------------------------------------------------------------


def accumulate(text: str, design) -> str:
    """``contract.accumulate`` for ``design``."""
    return accumulate_on(text, resolve(design))


def check_accumulation(before: str, after: str, design) -> dict:
    """The checker of ``contract.accumulate`` for ``design``."""
    return check_on(before, after, resolve(design))


__all__ = ["AccumulationError", "Accumulator", "accumulate", "accumulate_on", "check_accumulation", "check_on",
           "resolve"]
