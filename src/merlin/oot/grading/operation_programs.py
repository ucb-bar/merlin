"""Programs of single ISA operations on whole tensors (``dispatch_operation``), with operands and expected results.

A program has one operation, or several different ones in a row that share no value, since an operation can be wrong only after
another one has left its settings behind. Sizes are drawn around the tile of the device: smaller, equal, and several tiles with a
rest. Where the ISA takes a whole tensor, a program may give one row, one number for each row, or a number, as Merlin's placement
does, for either operand (:mod:`merlin.compiler.interface.operation`).

Operands and results are those of the ISA tests (:mod:`merlin.testgen.isa.expected`): special numbers, numbers of similar size,
and any codes. So are the scales of conversions, with the smallest and the largest one that the device holds. The device may be as far off as the design says. Some results cannot be judged, such as the small difference of two
large numbers. They are NaN in the expected results, and a grader accepts anything there.

Integers have one right result, which the body of the placed operation gives. Their operands are drawn here, and so are images for
an operation that pools (:mod:`merlin.compiler.interface.pooling`).

A matrix product of small floats (:mod:`merlin.compiler.interface.product`) has the exact result of each array of the design. If
they differ, the expected result is a tuple of them, and each number has to be equal to that of one array. Some rows and columns are
zeros, of either sign. After the first round every second program has two products that share the second factor.

One program in ``LONG`` has a single operation with one long direction of ``FAR`` tiles, and ``FEW`` numbers in the others. An operation that moves numbers has programs of its own
(:mod:`merlin.oot.grading.movement_programs`), behind those with each other operation alone. A design with whole products of integers
has other programs, in which operations read the results of each other (:mod:`merlin.oot.grading.integer_programs`).
"""

from __future__ import annotations

from dataclasses import replace
import itertools
from math import prod

import numpy as np

from merlin.compiler.interface.operation import ELEMENT, GROUP, WHOLE, Step, body, loops_of
from merlin.compiler.interface.pooling import Pool
from merlin.compiler.interface.product import Product, results as product_results
from merlin.contracts.isa.realize import Device, MoveOffer, ProductOffer, WindowOffer, formats_of
from merlin.contracts.numerics.arrays import decode, encode
from merlin.contracts.numerics.data_format import DataFormat, FloatType
from merlin.contracts.numerics.product import operand_codes
from merlin.verification.reference import evaluate, parse

SEVERAL = 4      # operations in a program with more than one
LONG = 20
FAR, FEW = (4, 32), (4, 8)
EXACT, PRODUCT = "exact", "product"
MULTIPLICATIONS = 1 << 27        # at most, in a large product, so that a simulator needs about a minute
JUDGED = 0.5     # the share of results that a draw needs
SUMS = (100, 1 << 15, 1 << 24, 1 << 30)       # how large int32 numbers get. A sum of two of them is still one.


def _size(rng, tile):
    """Smaller than a tile, one tile, or up to three of them."""
    low, high = [(1, tile), (tile, tile), (tile + 1, 3 * tile)][rng.integers(3)]
    return int(rng.integers(low, high, endpoint=True))


def _large(rng, tile, largest):
    """Rows, columns and depth of a product. Two of them can be as large as a layer, and one takes what is left."""
    sizes = {}
    for name in rng.permutation(["m", "n", "k"]):
        most = min(largest, MULTIPLICATIONS // prod(sizes.values()))
        size = int(rng.integers(min(most, max(tile, most // 4)), most, endpoint=True))
        sizes[name] = size // tile * tile if size > tile and rng.integers(3) == 0 else size
    return [sizes[name] for name in "mnk"]


def _forms(offer, rng, plain):
    """Which operands to give: the loops of a tensor, or None for a number."""
    constants = dict(offer.constants)
    forms = [None if place in constants else loops for place, loops in enumerate(loops_of(offer))]
    free = [place for place, loops in enumerate(forms) if loops == WHOLE]
    if not plain and len(forms) > 1:
        for place in free:
            forms[place] = [WHOLE, GROUP, ELEMENT, None][rng.integers(4)]
        if {loop for loops in forms for loop in loops or ()} != set(WHOLE):     # together they have to give the whole result
            forms[free[0]] = WHOLE
    return forms


def _operation(target, offer, rng, plain, sizes=None, even=None):
    """A step with this operation, its arguments, and its expected results. All numbers along the direction ``even`` are equal."""
    from merlin.testgen.isa import expected

    name, row, whole = offer.operation, dict(offer.formats), offer.operands[0][1]
    sizes = dict(zip(whole, sizes or (_size(rng, target.tile), _size(rng, target.tile)), strict=True))
    forms, constants = _forms(offer, rng, plain), dict(offer.constants)
    kinds = {key: target.formats[value].element for key, value in row.items()}
    profiles = [*expected.profiles(target, name, row, sizes), "positive"]
    if "reduce_sum" in offer.kinds:         # the order of a long sum decides whether extreme numbers leave the format on the way
        profiles = [profile for profile in profiles if profile not in ("pairs", "random")]
    best, scale = None, offer.scale and offer.operands[offer.scale[0]][0]
    converts = not {"quantize", "dequantize"}.isdisjoint(offer.kinds)
    for profile in rng.permutation(profiles):
        # A conversion that is plain or takes no scale has the scale 1, which is number 0.
        number = 0 if converts and (plain or not scale) else int(rng.integers(1 << 16))
        drawn = expected.draw(target, name, row, sizes, rng, "close" if profile == "positive" else str(profile), number)
        for (key, index), loops in zip(offer.operands, forms, strict=True):
            if key not in drawn:
                continue
            codes = drawn[key]["elements"]
            if profile == "positive":
                codes = encode(np.abs(decode(codes, kinds[key])), kinds[key])
            if tuple(index) == whole and loops != WHOLE:       # one part of the tensor, repeated
                part = codes[tuple(slice(None) if loop in (loops or ()) else slice(1) for loop in WHOLE)]
                codes = np.broadcast_to(part, codes.shape)
            if tuple(index) == whole and even is not None:
                codes = np.broadcast_to(codes.take([0], even), codes.shape)
            drawn[key] = {"elements": codes}
        found = expected.results(target, name, row, sizes, drawn)
        share = min(result.known.mean() for result in found.values())
        if best is None or share > best[0]:
            best = share, drawn, found
        if share >= JUDGED:
            break
    _, drawn, found = best

    operands, arguments = [], []
    for place, ((key, index), loops) in enumerate(zip(offer.operands, forms, strict=True)):
        if loops is None:
            number = constants[place] if place in constants else float(decode(drawn[key]["elements"].flat[0], kinds[key]))
            if key != scale or number != 1 or len(offer.kinds) > 1:     # a conversion without a scale has none in the program
                operands.append(number)
            continue
        codes = drawn[key]["elements"]
        if tuple(index) == whole and loops != WHOLE:
            codes = codes[tuple(slice(None) if loop in loops else 0 for loop in WHOLE)]
        operands.append(loops)
        arguments.append(_stored(codes, kinds[key]))
    step = Step(name, offer.kinds, tuple(operands), *sizes.values(), offer.elements, offer.leading, len(offer.results) > 1)
    results = []
    for key, _ in offer.results:
        codes, known = found[key].planes["elements"], found[key].known
        if found[key].tolerance is None:
            if not known.all():
                raise ValueError(f"{name}: a result without a tolerance cannot be judged")
            results.append(_stored(codes, kinds[key]))
        else:
            results.append(np.where(known, decode(codes, kinds[key]), np.nan))
    return step, arguments, results, next(iter(found.values())).tolerance


def _whole_numbers(target, offer, rng, plain, sizes=None):
    """A step on integers and its arguments. A number is a constant of the ISA, a scale that mostly brings the results close to int8,
    or an integer in place of a tensor. FP32 has to hold it, and it may be larger than the numbers of the tensors."""
    forms, constants = _forms(offer, rng, plain), dict(offer.constants)
    sizes = sizes or (_size(rng, target.tile), _size(rng, target.tile))
    wide = offer.elements[0] == "i32"
    largest = SUMS[rng.integers(len(SUMS))] if wide else 127
    operands, arguments = [], []
    for place, loops in enumerate(forms):
        if loops is not None:
            operands.append(loops)
            arguments.append(rng.integers(-largest - 1, largest, [sizes[loop] for loop in loops], np.int32 if wide else np.int8, endpoint=True))
        elif place in constants:
            operands.append(constants[place])
        elif offer.operands[place][1]:
            operands.append(float(rng.integers(-1000, 1000, endpoint=True)))
        else:
            operands.append(float(np.float32(rng.choice([1, 0.5, rng.uniform(0.2, 3)]) * (128 / largest if wide else 1))))
    return Step(offer.operation, offer.kinds, tuple(operands), *sizes, offer.elements), arguments


def _image(target, offer, rng):
    """A step that pools an image, and the image."""
    ways = [(window, strides) for window in itertools.product(range(1, 9), repeat=2) for strides in itertools.product(range(1, 9), repeat=2)
            if window != (1, 1) and offer.fits(window, strides)]
    window, strides = ways[rng.integers(len(ways))]
    spatial = [int(rng.integers(size, 2 * target.tile)) for size in window]
    step = Pool(offer.operation, (offer.kind,), (int(rng.integers(1, 3)), *spatial, _size(rng, target.tile)), window, strides, offer.element)
    limits = np.iinfo(np.dtype(offer.element.replace("i", "int")))
    return step, [rng.integers(limits.min, limits.max, step.image, limits.dtype, endpoint=True)]


def _matrices(target, offer, rng, largest, sizes=None):
    """A step that multiplies matrices, its operands, and its expected results. Above three tiles, ``largest`` asks for one large
    product."""
    from merlin.testgen.isa import samples

    design, rules = target.design, [target.design.numerics["products"][name] for name, _ in offer.arrays]
    kind = next(kind.element for kind in formats_of(design).values() if isinstance(kind.element, FloatType) and kind.element.mlir == offer.element)
    total = formats_of(design)[rules[0]["total"]].element
    allowed = set.intersection(*(set(operand_codes(rule, kind).tolist()) for rule in rules))
    large = largest > 3 * target.tile
    if sizes or large:
        many, (m, n, k) = 1, sizes or _large(rng, target.tile, largest)
    else:
        many, (m, n, k) = int(rng.choice([1, 1, 1, rng.integers(2, 5)])), (_size(rng, target.tile) for _ in range(3))
    transposed, plain = bool(rng.choice(offer.layouts)), DataFormat("plain", kind)
    zeros = [code for code in sorted(allowed) if decode(np.array(code), kind) == 0]
    factors, found = ([], []), []
    while len(found) < many:
        shapes = (m, k), (k, n)
        if large:           # numbers of ordinary data, since the other profiles look at every single term
            drawn = [samples.ordinary(plain, axes, rng.normal(0, rng.uniform(0.2, 2), shape), None, list(allowed))
                     for axes, shape in zip((samples.LINES, samples.COLUMNS), shapes)]
        else:
            drawn = samples.contraction(rules[0], [plain, plain], shapes, rng, profile=str(rng.choice(["normal", "random", "corners", "cancel"])))
        codes = [np.where(np.isin(one["elements"], list(allowed)), one["elements"], 0) for one in drawn]
        if not large and rng.integers(2):
            codes = [np.where(rng.random(lanes) < 0.25, rng.choice(zeros, lanes), one) for one, lanes in zip(codes, ((m, 1), (1, n)))]
        values = product_results(design, offer, *(decode(one, kind) for one in codes))
        if all(inside.all() for _, inside in values):
            found.append([value for value, _ in values])
            for one, factor in zip((codes[0], codes[1].T if transposed else codes[1]), factors):
                factor.append(one)
    joined = np.stack if many > 1 else lambda one: one[0]
    results = [_stored(joined(one), total) for one in zip(*found, strict=True)]
    return (Product((many, m, n, k), transposed, (offer.element, offer.result), offer.operation),
            [_stored(joined(one), kind) for one in factors], [results[0] if len(results) == 1 else tuple(results)])


def _halves(step, arguments, results, tolerance):
    """One product as two calls, each with half of the rows and both with the same second factor, and what each call reads."""
    (_, m, n, k), (first, second), (result,) = step.sizes, arguments, results
    made = []
    for rows in slice(m // 2), slice(m // 2, m):
        part = tuple(one[rows] for one in result) if isinstance(result, tuple) else result[rows]
        made.append((replace(step, sizes=(1, len(first[rows]), n, k)), [first[rows]], [part], tolerance))
    made[0][1].append(second)
    return made, [[0, 1], [2, 1]]


def _stored(codes, kind):
    from merlin.verification.reference import storage_dtype

    return np.ascontiguousarray(codes).astype(f"<u{kind.bits // 8}").view(storage_dtype(kind.mlir))


def _long(target, offers, rng):
    """One operation with one long direction, and its row of a program. Mostly a sum goes along it, since each part of a sum may round.
    Its numbers are equal, so that each part rounds the same way."""
    from merlin.oot.grading import movement_programs

    ways = [(offer, side) for offer in offers if not isinstance(offer, WindowOffer) for side in range(3 if isinstance(offer, ProductOffer) else 2)]
    along = [(offer, side) for offer, side in ways if (side == 2 if isinstance(offer, ProductOffer) else
                                                       "reduce_sum" in offer.kinds and side != offer.leading)]
    ways = along if along and rng.integers(4) else ways
    offer, side = ways[rng.integers(len(ways))]
    sizes = [int(rng.integers(*FEW, endpoint=True)) for _ in range(2 + isinstance(offer, ProductOffer))]
    sizes[side] = int(rng.integers(FAR[0] * target.tile, FAR[1] * target.tile, endpoint=True))
    if isinstance(offer, MoveOffer):
        step = movement_programs.movement(target, offer, rng, sizes)
        return offer, (step, *movement_programs.moved(step, rng), None)
    if isinstance(offer, ProductOffer):
        return offer, (*_matrices(target, offer, rng, 0, sizes), None)
    if offer.exact:
        return offer, (*_whole_numbers(target, offer, rng, False, sizes), None, None)
    return offer, _operation(target, offer, rng, False, sizes, side if (offer, side) in along else None)


def program(design, steps, uses=None, also=()):
    """``forward`` calls each step and returns the results that no step reads, and those in ``also``. ``uses`` has the values that each
    step reads: the number of an argument of ``forward``, or (step, result). Without it every step has arguments of its own."""
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.operation import attributes
    from merlin.compiler.placement.outlined import UNITS, insert, verify

    types, numbers = [step.types() for step in steps], itertools.count()
    uses = uses or [[next(numbers) for _ in own] for own, _ in types]
    takes = {value: kind for used, (own, _) in zip(uses, types, strict=True) for value, kind in zip(used, own, strict=True) if isinstance(value, int)}
    block = Block(arg_types=[takes[place] for place in range(len(takes))])
    made = {(place, result): kind for place, (_, results) in enumerate(types) for result, kind in enumerate(results)}
    last = [value for value in made if value in also or not any(value in used for used in uses)]
    module = builtin.ModuleOp([func.FuncOp("forward", (block.arg_types, [made[value] for value in last]), Region(block))])
    module.attributes[UNITS] = builtin.DictionaryAttr({design.name: builtin.StringAttr(design.sha256)})
    values, none = dict(enumerate(block.args)), builtin.DenseArrayBase.from_list(builtin.i64, [])
    for place, (step, used, (_, results)) in enumerate(zip(steps, uses, types, strict=True)):
        call = insert(module, [values[value] for value in used], results, lambda step=step: Region(body(step)), {
            "unit": builtin.StringAttr(design.name), "sites": builtin.ArrayAttr([]), "resident": none, "resident_results": none,
            **attributes(step)})
        block.add_op(call)
        values |= {(place, result): value for result, value in enumerate(call.results)}
    block.add_op(func.ReturnOp(*(values[value] for value in last)))
    module.verify()
    verify(module, [design])
    return ir.print_generic(module)


def draw(design, operations, number, seed, largest=0, scales=True):
    """Program ``number`` of a sequence: first each of the operations alone, then alone in other forms or several of them.
    Matrix products have up to three tiles in each direction, or one of them up to ``largest`` rows, columns and depth.
    Without ``scales`` every conversion has the scale 1. The programs with a long direction and those that move numbers are in between, and
    the other programs do not depend on them.

    Returns its name, text, shape, arguments, expected results and tolerance. One tolerance holds for the whole program, so only
    operations that share it come together."""
    from merlin.oot.grading import integer_programs, movement_programs
    from merlin.testgen.isa.sizes import Description

    rng, target, device = np.random.default_rng([seed, number]), Description(design), Device(
        design, lambda name, scale=False: scales or not scale)
    offers = {}
    for offer in (*device.offers, *device.windows, *device.products, *device.moves, *device.scaled):
        offers.setdefault(offer.operation, []).append(offer)
    if missing := set(operations) - offers.keys():
        raise ValueError(f"{design.name} has no single operation on tensors named {', '.join(sorted(missing))}")
    if device.scaled:
        return integer_programs.draw(target, {name: offers[name] for name in operations}, number, rng, largest)
    if number % LONG == LONG - 1:
        offer, row = _long(target, [offer for name in operations for offer in offers[name]], rng)
        text, results = program(design, [row[0]]), row[2]
        return f"long_{offer.operation}", text, _shape([row]), row[1], evaluate(parse(text), row[1]) if results is None else results, row[3]
    number -= number // LONG
    moves = [name for name in operations if isinstance(offers[name][0], MoveOffer)]
    operations = [name for name in operations if name not in moves]
    if moves and (not operations or 0 <= number - len(operations) < 2 * len(moves)):
        place = number - len(operations) if operations else number
        name = moves[place // 2 % len(moves)]
        kind, made = ("shared", movement_programs.shared) if place % 2 else ("alone", movement_programs.alone)
        steps, uses, arguments, expected, tolerance = made(target, offers[name], [offer for name in operations for offer in offers[name]], rng)
        return f"{name}_{kind}", program(design, steps, uses), _shape([(step,) for step in steps]), arguments, expected, tolerance
    if number >= len(operations):
        number -= 2 * len(moves)
    rng = np.random.default_rng([seed, number])
    first = operations[number % len(operations)]
    chosen = [first]
    first_round = number < len(operations)
    several = not first_round and rng.integers(2)
    if several:
        others = [name for name in operations if name != first and _tolerance(offers[name][0]) == _tolerance(offers[first][0])]
        chosen += [others[place] for place in rng.permutation(len(others))[:SEVERAL - 1]]
    chosen = [offers[name][rng.integers(len(offers[name]))] for name in chosen]
    if _tolerance(chosen[0]) == EXACT:
        rows = [_image(target, offer, rng) if isinstance(offer, WindowOffer) else _whole_numbers(target, offer, rng, first_round) for offer in chosen]
        text, arguments = program(design, [step for step, _ in rows]), [value for _, own in rows for value in own]
        return _label(chosen), text, _shape(rows), arguments, evaluate(parse(text), arguments), None
    rows = [(*_matrices(target, offer, rng, largest), None) if isinstance(offer, ProductOffer) else _operation(target, offer, rng, first_round)
            for offer in chosen]
    chosen, rows = zip(*((offer, row) for offer, row in zip(chosen, rows) if row[3] == rows[0][3]))      # a scale changes it
    uses = None
    if several and isinstance(chosen[0], ProductOffer) and rows[0][0].sizes[0] == 1 < rows[0][0].sizes[1] and largest <= 3 * target.tile:
        chosen, (rows, uses) = chosen * 2, _halves(*rows[0])
    return (_label(chosen), program(design, [row[0] for row in rows], uses), _shape(rows), [value for row in rows for value in row[1]],
            [value for row in rows for value in row[2]], rows[0][3])


def _tolerance(offer):
    return PRODUCT if isinstance(offer, ProductOffer) else EXACT if isinstance(offer, WindowOffer) or offer.exact else offer.tolerance


def _label(offers):
    return offers[0].operation if len(offers) == 1 else f"{offers[0].operation}_and_{len(offers) - 1}"


def _shape(rows):
    return {"operations": len(rows), "elements": sum(prod(step.image if isinstance(step, Pool) else step.sizes) for step, *_ in rows)}
