"""Programs of single ISA operations on whole tensors (``dispatch_operation``), with operands and expected results.

A program has one operation, or several different ones in a row that share no value, since an operation can be wrong only after
another one has left its settings behind. Sizes are drawn around the tile of the device: smaller, equal, and several tiles with a
rest. Where the ISA takes a whole tensor, a program may give one row, one number for each row, or a number, as Merlin's placement
does, for either operand (:mod:`merlin.compiler.interface.operation`).

Operands and results are those of the ISA tests (:mod:`merlin.testgen.isa.expected`): special numbers, numbers of similar size,
and any codes. The device may be as far off as the design says. Some results cannot be judged, such as the small difference of two
large numbers. They are NaN in the expected results, and a grader accepts anything there.
"""

from __future__ import annotations

import numpy as np

from merlin.compiler.interface.operation import ELEMENT, GROUP, WHOLE, Step, body
from merlin.contracts.isa.realize import Device
from merlin.contracts.numerics.arrays import decode, encode

SEVERAL = 4      # operations in a program with more than one
JUDGED = 0.5     # the share of results that a draw needs


def _size(rng, tile):
    """Smaller than a tile, one tile, or up to three of them."""
    low, high = [(1, tile), (tile, tile), (tile + 1, 3 * tile)][rng.integers(3)]
    return int(rng.integers(low, high, endpoint=True))


def _forms(offer, rng, plain):
    """Which operands to give: the loops of a tensor, or None for a number."""
    whole, constants = offer.operands[0][1], dict(offer.constants)
    known = {whole: WHOLE, whole[:1]: GROUP, whole[1:]: ELEMENT, (): None}
    forms = [None if place in constants else known[tuple(index)] for place, (_, index) in enumerate(offer.operands)]
    free = [place for place, loops in enumerate(forms) if loops == WHOLE]
    if not plain and len(forms) > 1:
        for place in free:
            forms[place] = [WHOLE, GROUP, ELEMENT, None][rng.integers(4)]
        if {loop for loops in forms for loop in loops or ()} != set(WHOLE):     # together they have to give the whole result
            forms[free[0]] = WHOLE
    return forms


def _operation(target, offer, rng, plain):
    """A step with this operation, its arguments, and its expected results."""
    from merlin.testgen.isa import expected

    name, row, whole = offer.operation, dict(offer.formats), offer.operands[0][1]
    sizes = dict(zip(whole, (_size(rng, target.tile), _size(rng, target.tile)), strict=True))
    forms, constants = _forms(offer, rng, plain), dict(offer.constants)
    kinds = {key: target.formats[value].element for key, value in row.items()}
    profiles = [*expected.profiles(target, name, row, sizes), "positive"]
    if "reduce_sum" in offer.kinds:         # the order of a long sum decides whether extreme numbers leave the format on the way
        profiles = [profile for profile in profiles if profile not in ("pairs", "random")]
    best = None
    for profile in rng.permutation(profiles):
        drawn = expected.draw(target, name, row, sizes, rng, "close" if profile == "positive" else str(profile),
                              int(rng.integers(1 << 16)))
        for (key, index), loops in zip(offer.operands, forms, strict=True):
            if key not in drawn:
                continue
            codes = drawn[key]["elements"]
            if profile == "positive":
                codes = encode(np.abs(decode(codes, kinds[key])), kinds[key])
            if key == "scale":
                codes = np.asarray(kinds[key].encode(1.0))
            elif tuple(index) == whole and loops != WHOLE:       # one part of the tensor, repeated
                part = codes[tuple(slice(None) if loop in (loops or ()) else slice(1) for loop in WHOLE)]
                codes = np.broadcast_to(part, codes.shape)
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
        if key == "scale":
            continue                    # a program scales in a step of its own
        if loops is None:
            operands.append(constants[place] if place in constants else float(decode(drawn[key]["elements"].flat[0], kinds[key])))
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


def _stored(codes, kind):
    from merlin.verification.reference import storage_dtype

    return np.ascontiguousarray(codes).astype(f"<u{kind.bits // 8}").view(storage_dtype(kind.mlir))


def program(design, steps):
    """``forward`` calls each step with arguments of its own and returns all results."""
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.operation import attributes
    from merlin.compiler.placement.outlined import UNITS, insert, verify

    types = [step.types() for step in steps]
    takes, gives = ([kind for pair in types for kind in pair[side]] for side in (0, 1))
    block = Block(arg_types=takes)
    module = builtin.ModuleOp([func.FuncOp("forward", (takes, gives), Region(block))])
    module.attributes[UNITS] = builtin.DictionaryAttr({design.name: builtin.StringAttr(design.sha256)})
    calls, arguments, none = [], iter(block.args), builtin.DenseArrayBase.from_list(builtin.i64, [])
    for step, (own, results) in zip(steps, types, strict=True):
        calls.append(insert(module, [next(arguments) for _ in own], results, lambda step=step: Region(body(step)), {
            "unit": builtin.StringAttr(design.name), "sites": builtin.ArrayAttr([]), "resident": none, "resident_results": none,
            **attributes(step)}))
    block.add_ops((*calls, func.ReturnOp(*(value for call in calls for value in call.results))))
    module.verify()
    verify(module, [design])
    return ir.print_generic(module)


def draw(design, operations, number, seed):
    """Program ``number`` of a sequence: first each of the operations alone, then alone in other forms or several of them.

    Returns its name, text, shape, arguments, expected results and tolerance. One tolerance holds for the whole program, so only
    operations that share it come together."""
    from merlin.testgen.isa.sizes import Description

    rng, target = np.random.default_rng([seed, number]), Description(design)
    offers = {offer.operation: offer for offer in Device(design).offers}
    if missing := set(operations) - offers.keys():
        raise ValueError(f"{design.name} has no single operation on tensors named {', '.join(sorted(missing))}")
    first = offers[operations[number % len(operations)]]
    chosen = [first]
    alone = number < len(operations)
    if not alone and rng.integers(2):
        others = [offers[name] for name in operations if name != first.operation and offers[name].tolerance == first.tolerance]
        chosen += [others[place] for place in rng.permutation(len(others))[:SEVERAL - 1]]
    rows = [_operation(target, offer, rng, alone) for offer in chosen]
    steps = [row[0] for row in rows]
    label = first.operation if len(rows) == 1 else f"{first.operation}_and_{len(rows) - 1}"
    shape = {"operations": len(steps), "elements": sum(step.group * step.element for step in steps)}
    return (label, program(design, steps), shape, [value for row in rows for value in row[1]],
            [value for row in rows for value in row[2]], rows[0][3])
