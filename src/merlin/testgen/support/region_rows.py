"""Derive the programs a region row must accept and the ones one step outside each of its bounds."""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects.builtin import IntegerType, TensorType
from xdsl.ir import Block

from merlin.compiler.frontend.prepare import ALLOWED_ELEMENTS
from merlin.compiler.interface.regions import COPY, Access, emit
from merlin.contracts.numerics.arithmetic import evaluate_scalar, signed_bounds
from merlin.contracts.numerics.readout import SCALED, UNSCALED
from merlin.contracts.numerics.regions import OPAQUE

PROBE_TERMS = 1 << 17
NOT_A_COPY = 1
IRREGULAR = (5**0.5 - 1) / 2  # A multiple of it has no regular pattern in its bits.
TRANSPOSED = ((0, 1), (1, 0))


@dataclass(frozen=True)
class Obligation:
    form: str
    exit: str
    geometry: str
    expect_match: bool
    block: Block


def _tensor(bits, *shape):
    return TensorType(IntegerType(bits), shape)


def _signed_widths(design):
    return {f["bits"] for f in design.numerics["formats"].values() if f["kind"] == "signed_integer"}


def _sum_wraps(design, fmt):
    least, greatest = signed_bounds(design.numerics["formats"][fmt]["bits"])
    adds = {rule["add"] for rule in design.numerics["reductions"].values() if rule["accumulator"] == fmt}
    return bool(adds) and all(
        add and evaluate_scalar(design.numerics["functions"][add], greatest, 1) == least for add in adds)


def region_obligations(design, name):
    """Yield each exit at tile and tail shapes, then programs at and just past every bound, and one far past the widest weight."""
    edge = max(m["row_elements"] for m in design.software["memories"].values())
    shapes = {"tile": (edge, edge), "tail": (edge + 1, edge + 3)}
    row = design.software["region_mappings"][name]
    return _copies(design, shapes) if row["result"] == OPAQUE else _sums(design, name, row, shapes)


def _copies(design, shapes):
    widths = sorted(bits for bits in _signed_widths(design) if bits % 8 == 0)
    moved = [Access(0, TRANSPOSED, (0, 0))]
    for geometry, shape in shapes.items():
        for bits in widths:
            source = _tensor(bits, *shape[::-1])
            yield Obligation(f"copy.i{bits}", COPY, geometry, True, emit(design, shape, (), moved, [source]))
        yield Obligation("constant", COPY, geometry, True, emit(design, shape, (), [], [], constant=7))
        shifted = [Access(0, TRANSPOSED, (-1, 1))]
        yield Obligation("copy.partial", COPY, geometry, True,
                         emit(design, shape, (), shifted, [_tensor(widths[0], *shape[::-1])], constant=7))
    raw = next((key for key, path in design.numerics["readouts"].items() if not path["steps"]), None)
    if raw is None:
        return
    shape = shapes["tail"]
    source = _tensor(widths[0], *shape[::-1])
    for form, accesses in (("terms.above", [Access(i, TRANSPOSED, (0, 0)) for i in range(2)]),
                           ("weight.above", [Access(0, TRANSPOSED, (0, 0), 2)])):
        yield Obligation(form, COPY, "tail", False,
                         emit(design, shape, (), accesses, [source] * len(accesses), exit=raw))


def _sums(design, name, row, shapes):
    formats, readouts = design.numerics["formats"], design.numerics["readouts"]
    bindings = design.software["readout_bindings"][name]
    widths = [formats[fmt]["bits"] for fmt in row["inputs"]]
    least, greatest = signed_bounds(formats[row["result"]]["bits"])
    low, high = row["weights"]
    unit = min(max(low, 1), high)

    def one(form, exit, geometry, *, bits=widths[0], weight=unit, legal=True, **readout):
        shape = shapes[geometry]
        return Obligation(form, exit, geometry, legal, emit(
            design, shape, (), [Access(0, TRANSPOSED, (0, 0), weight)], [_tensor(bits, *shape[::-1])],
            exit=exit, **readout))

    raw = None
    for exit, binding in bindings.items():
        scaled = readouts[exit]["steps"] == SCALED
        if readouts[exit]["steps"] not in (*UNSCALED, SCALED):
            continue
        raw = raw if readouts[exit]["steps"] else raw or exit
        for geometry in shapes:
            for bits in widths:
                yield one(f"terms.least.i{bits}", exit, geometry, bits=bits, constant=NOT_A_COPY,
                          scale=0.5 if scaled else None)
        if "relu_after_narrow" in binding:
            yield one("relu", exit, "tail", scale=0.5, relu=True)
            if low < 0:
                yield one("relu.negated", exit, "tail", weight=-1, scale=0.5, relu=True)
    if raw is None:
        return

    past = [("weight.below", low - 1, False), ("weight.above", high + 1, False)] if (low, high) != (least, greatest) else []
    for form, weight, legal in (("weight.least", low, True), ("weight.greatest", high, True), *past):
        for bits in widths:
            yield one(f"{form}.i{bits}", raw, "tail", bits=bits, weight=weight, legal=legal, constant=NOT_A_COPY)
    if max(widths) > widths[0] and high == max(max(r["weights"]) for r in design.software["region_mappings"].values()):
        far = round(greatest * IRREGULAR)
        yield one(f"weight.far.i{max(widths)}", raw, "tail", bits=max(widths), weight=far, legal=low <= far <= high)
    if foreign := next((bits for bits in (8, 16, 32) if bits not in widths and f"i{bits}" in ALLOWED_ELEMENTS
                        and signed_bounds(bits)[1] <= greatest), None):
        yield one(f"input.i{foreign}", raw, "tail", bits=foreign, legal=False)

    def total(form, count, legal, constant=0):
        return Obligation(form, raw, "line", legal, emit(
            design, (1,), (count,), [Access(0, ((0, 1),), (0,), weight)], [_tensor(widths[0], count)],
            constant=constant, exit=raw))

    narrow = signed_bounds(widths[0])
    weight = max(max(low, narrow[0]), min(high, narrow[1]), key=abs)
    ends = [weight * value for value in narrow]
    fitting = min(greatest // max(ends), least // min(ends))
    bound = min(fitting, row["terms"] or fitting)
    yield total("terms.greatest", min(bound, PROBE_TERMS), True)
    wraps = _sum_wraps(design, row["result"])
    if bound <= PROBE_TERMS:
        yield total("terms.above", bound + 1, wraps and bound != row["terms"])
    few = min(bound, shapes["tail"][0])
    room = greatest - few * max(ends)
    yield total("sum.greatest", few, True, room)
    yield total("sum.above", few, wraps, room + 1)
