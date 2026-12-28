"""Float computations that a device does in its own arithmetic: matrix products and vector operations.

The body keeps the operations of the program. A device rounds in other places, so its result differs from the body. Only the
error limit that the design declares for the mapping in app.py (``contracts.applications.device_errors``) allows that.

A **product** widens both factors, multiplies and adds them, and rounds the sums once if they are wider than the result. The
second factor is [k, n] or, for a mapping that takes its weights transposed, [n, k]. A first axis counts independent products.
A product has any size: the compiler of the design cuts it into tiles.

**Lanes** are loops over BF16 numbers that compute each result from the numbers at the same place, in one tile of the mapping.
A mapping takes them if its operation gives the same numbers (:func:`computed_by`), whatever the operation is called.
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from xdsl.dialects import arith, builtin, func
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp

from merlin.compiler.frontend import ir
from merlin.contracts.applications import accepted_device_error
from merlin.contracts.numerics.elementwise import BINARY

from . import InterfaceError
from .moves import casts

NEAR = 2.0**-5


@dataclass(frozen=True)
class FloatProduct:
    batch: int | None
    m: int
    k: int
    n: int
    transposed: bool
    operand: str
    result: str


@dataclass(frozen=True)
class FloatLanes:
    shape: tuple[int, int]


def _require(condition, message):
    if not condition:
        raise InterfaceError(message)


def swaps(op):
    """A transpose of the last two axes."""
    order = list(op.permutation.get_values()) if isinstance(op, TransposeOp) else []
    return len(order) >= 2 and order == [*range(len(order) - 2), len(order) - 1, len(order) - 2]


def recognize(block) -> FloatProduct | FloatLanes:
    """Decode the body of a placed float computation."""
    end = block.last_op
    _require(isinstance(end, func.ReturnOp) and len(end.operands) == 1, "a float computation has one result")
    kind = end.operands[0].type
    if any(value.type != kind for value in block.args):
        return _product(block, end.operands[0])
    _require(kind.element_type == builtin.bf16 and len(kind.get_shape()) == 2, "float lanes are BF16 matrices")
    _require(any(not isinstance(op, (YieldOp, arith.ConstantOp, arith.ExtFOp, arith.TruncFOp))
                 for loop in block.ops if isinstance(loop, GenericOp) for op in loop.body.block.ops),
             "float lanes compute something")
    return FloatLanes(kind.get_shape())


def _product(block, result) -> FloatProduct:
    root = result.owner.inputs[0].owner if casts(result.owner, arith.TruncFOp) else result.owner
    _require(ir.float_product(root) and all(casts(value.owner, arith.ExtFOp) for value in root.inputs),
             "a float product widens two matrices, adds their products to zero and rounds the sums at most once")
    left, right = (value.owner.inputs[0] for value in root.inputs)
    if transposed := swaps(right.owner):
        right = right.owner.inputs[0]
    _require((left, right) == tuple(block.args) and left.type.element_type == right.type.element_type,
             "a float product multiplies its two arguments, in order and of one format")
    *batch, m, k = left.type.get_shape()
    return FloatProduct(*batch or [None], m, k, result.type.get_shape()[-1], transposed,
                        ir.element_type(left.type), ir.element_type(result.type))


def product_formats(design):
    """The element types of the operands and the result of each matmul mapping that has an error limit."""
    from .tiles import _element

    rules = {name: design.numerics["reductions"][row["reduction"]] for name, row in design.software["mappings"].items()
             if accepted_device_error(design, name) is not None}
    return {name: tuple(_element(design.numerics["formats"][rule[role]]) for role in ("operand", "result"))
            for name, rule in rules.items()}


def lane_mappings(design, block):
    """The mappings with an error limit that compute this body and have a tile for it. Those with one operand come first, so
    a design with a ReLU does not use its maximum with a zero for it."""
    rows, columns = recognize(block).shape
    found = computed_by(design, block, [
        name for name, row in design.software.get("elementwise_mappings", {}).items()
        if accepted_device_error(design, name) is not None and rows <= row["max_rows"] and columns <= row["columns"]])
    return sorted(found, key=lambda name: len(found[name]))


def device_lanes(design, name, operands, shape):
    """The BF16 words that a vector operation of the design computes."""
    from merlin.verification.tile_numerics import evaluate

    rule = {"rule": design.software["elementwise_mappings"][name]["semantics"]}
    return evaluate(design.numerics, rule, [np.broadcast_to(np.asarray(words, np.uint16), shape) for words in operands], shape)


def computed_by(design, block, names):
    """The vector operations among ``names`` that compute a body, each with what it reads for every operand: ``("operand",
    index)`` or ``("word", BF16 bits)``.

    The body and the operation get the same numbers: of both signs, above zero, and of the size of the literals in the body. In
    each group most results have to be within ``NEAR`` of each other: BF16 numbers are 2**-7 apart, and a device may truncate
    twice. Outliers may come from the ends of a table.
    """
    from merlin.verification.reference import ReferenceError, evaluate_lanes, storage_dtype
    from merlin.verification.row_programs import _bits, _wide

    literals = [op.value.value.data for op in block.walk()
                if isinstance(op, arith.ConstantOp) and isinstance(op.value, builtin.FloatAttr)]
    operands = [("operand", index) for index in range(len(block.args))]
    pairs = list(permutations(operands)) if len(operands) == 2 else [
        (*operands, *operands), *(pair for word in dict.fromkeys(_bits(literals).tolist())
                                  for pair in permutations((*operands, ("word", word))))]
    rng = np.random.default_rng(0)
    numbers = _bits(np.stack([rng.normal(0, 2, (2, 64)), rng.uniform(0.25, 4, (2, 64)), *(
        size * rng.uniform(-4, 4, (2, 64)) for size in map(abs, literals) if 0 < size < np.inf)], axis=1))
    try:
        body, = evaluate_lanes(block, [row.ravel().view(storage_dtype("bf16")) for row in numbers[:len(operands)]])
    except ReferenceError:
        return {}
    wanted = np.asarray(body, np.float32).reshape(-1, 64)
    known = np.isfinite(wanted)
    if (known.sum(axis=1) < 16).any():
        return {}

    def same(name, choice):
        words = [numbers[value] if kind == "operand" else value for kind, value in choice]
        with np.errstate(all="ignore"):
            near = np.abs(_wide(device_lanes(design, name, words, wanted.shape)) - wanted) <= NEAR * np.abs(wanted)
        return ((near & known).sum(axis=1) >= 7 / 8 * known.sum(axis=1)).all()

    found = {}
    for name in names:
        rule = design.numerics["elementwise"][design.software["elementwise_mappings"][name]["semantics"]]
        choices = pairs if BINARY & set(rule["operations"]) else [tuple(operands)] if len(operands) == 1 else []
        if (choice := next((choice for choice in choices if same(name, choice)), None)) is not None:
            found[name] = choice
    return found


def mapping(design, name, block):
    """Bind a body to a mapping of the design, and decode it."""
    found = recognize(block)
    if isinstance(found, FloatLanes):
        _require(name in lane_mappings(design, block), "float lanes need an error limit and a vector operation that computes them")
    else:
        formats = tuple(map(str, product_formats(design).get(name, ())))
        _require(formats == (found.operand, found.result)
                 and (design.software["mappings"][name]["transpose_weights"] or not found.transposed),
                 "a float product needs an error limit and a matmul mapping with its formats and its order of the weights")
    return found
