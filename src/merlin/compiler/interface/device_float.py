"""Float computations of a program that a device computes in its own arithmetic: matrix products and vector operations.

The body keeps the operations of the program. A device rounds in other places, so its result differs from the body. Only the
error limit that the design declares for the mapping in app.py (``contracts.applications.device_errors``) allows that.

A **product** widens both factors, multiplies and adds them, and rounds the sums once if they are wider than the result. The
second factor is [k, n] or, for a mapping that takes its weights transposed, [n, k]. Products that share nothing, such as the
channels of a depthwise convolution, are one call with a first axis that counts them. A product has any size: the compiler of
the design cuts it into tiles.

**Lanes** are a loop over BF16 numbers that computes each result from the numbers at the same place. They fit in one tile of the
mapping. A mapping takes them if its operation gives the same numbers (:func:`computed_by`), whatever the program or the design
calls the operation.
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from xdsl.dialects import arith, builtin, func
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp
from xdsl.ir import Operation
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.contracts.applications import accepted_device_error
from merlin.contracts.numerics.arithmetic import floating
from merlin.contracts.numerics.elementwise import BINARY, UNARY, direct

from . import InterfaceError


@dataclass(frozen=True)
class FloatProduct:
    batch: int | None
    m: int
    k: int
    n: int
    transposed: bool
    operand: str
    computed: str
    result: str


@dataclass(frozen=True)
class FloatLanes:
    """The scalar operations of the loop, in program order, and the shape of every tensor."""

    operations: tuple[str, ...]
    shape: tuple[int, int]


NEAR = 2.0**-5


def casts(op, kind):
    """The casts of a loop that does nothing else to its one input, or None."""
    if (not isinstance(op, GenericOp) or len(op.inputs) != 1 or len(op.outputs) != 1 or len(op.results) != 1
            or op.library_call is not None or any(i.data.value != "parallel" for i in op.iterator_types)
            or any(m.data != AffineMap.identity(len(op.iterator_types)) for m in op.indexing_maps)):
        return None
    *steps, end = op.body.block.ops
    value = op.body.block.args[0]
    for step in steps:
        if not isinstance(step, kind) or step.operands[0] is not value or getattr(step, "roundingmode", None):
            return None
        value = step.results[0]
    return tuple(steps) if steps and isinstance(end, YieldOp) and tuple(end.operands) == (value,) else None


def swaps(op):
    """A transpose of the last two axes."""
    if not isinstance(op, TransposeOp):
        return False
    order = list(op.permutation.get_values())
    return len(order) >= 2 and order == [*range(len(order) - 2), len(order) - 1, len(order) - 2]


def recognize(block) -> FloatProduct | FloatLanes:
    """Decode the body of a placed float computation."""
    end = block.last_op
    if not isinstance(end, func.ReturnOp) or len(end.operands) != 1 or len(block.args) not in (1, 2):
        raise InterfaceError("a device computes one float result from one or two tensors")
    if len({value.type for value in (*block.args, *end.operands)}) == 1:
        return _lanes(block)
    return _product(block, end)


def _lanes(block) -> FloatLanes:
    kind = block.args[0].type
    if (not isinstance(kind, builtin.TensorType) or kind.element_type != builtin.bf16 or len(kind.get_shape()) != 2
            or not isinstance(kind.encoding, builtin.NoneAttr)):
        raise InterfaceError("float lanes are dense rank-two BF16 tensors")
    loops = [op for op in block.ops if isinstance(op, GenericOp)]
    steps = tuple(op.name for loop in loops for op in loop.body.block.ops
                  if not isinstance(op, (YieldOp, arith.ConstantOp, arith.ExtFOp, arith.TruncFOp)))
    if not steps:
        raise InterfaceError("float lanes compute something")
    return FloatLanes(steps, kind.get_shape())


def _product(block, end) -> FloatProduct:
    if len(block.args) != 2:
        raise InterfaceError("a float product has two factors")
    root = end.operands[0].owner
    if len(casts(root, arith.TruncFOp) or ()) == 1:
        root = root.inputs[0].owner
    if not isinstance(root, Operation) or not ir.float_product(root):
        raise InterfaceError("a float product adds the products of two matrices to zero and rounds the sums at most once")
    sources = []
    for value in root.inputs:
        if casts(value.owner, arith.ExtFOp) is None:
            raise InterfaceError("a float product widens both of its factors")
        sources.append(value.owner.inputs[0])
    if transposed := swaps(sources[1].owner):
        sources[1] = sources[1].owner.operands[0]
    if any(value is not arg for value, arg in zip(sources, block.args, strict=True)):
        raise InterfaceError("a float product multiplies its arguments in order")
    operand = {ir.element_type(value.type) for value in sources}
    if len(operand) != 1:
        raise InterfaceError("a float product has one operand format")
    *batch, m, k = sources[0].type.get_shape()
    return FloatProduct(*batch or [None], m, k, root.results[0].type.get_shape()[-1], transposed, *operand,
                        ir.element_type(root.results[0].type), ir.element_type(end.operands[0].type))


def formats(design):
    """The element types of the operands and the result of each floating matmul mapping, and whether it takes its
    weights transposed. A mapping of a format that no tensor can hold is left out."""
    return {name: row for name in design.software["mappings"] if (row := _formats(design, name)) is not None}


def _formats(design, name):
    from .tiles import _element

    row = design.software["mappings"][name]
    reduction = design.numerics["reductions"][row["reduction"]]
    try:
        operand, result = (_element(design.numerics["formats"][reduction[key]]) for key in ("operand", "result"))
    except InterfaceError:
        return None
    if not all(isinstance(value, builtin.AnyFloat) for value in (operand, result)):
        return None
    return operand, result, row["transpose_weights"]


def vector_operations(design):
    """The number of operands of each vector operation that computes one BF16 number from one or two BF16 numbers."""
    formats, found = design.numerics["formats"], {}
    for name, row in design.software.get("elementwise_mappings", {}).items():
        rule = design.numerics["elementwise"][row["semantics"]]
        lane = all(formats[rule[key]] == floating("bf16.raw", 16) for key in ("format", "output") if key in rule)
        if (not lane or "columns" not in row or not direct(row["instruction"]) or "reduction" in rule
                or set(rule["operations"]) & UNARY or rule["rounding"] == "function"
                and len(design.numerics["functions"][rule["function"]]["arguments"]) != 1):
            continue
        found[name] = 2 if set(rule["operations"]) & BINARY else 1
    return found


def device_lanes(design, name, operands, shape):
    """The BF16 words that a vector operation of the design computes."""
    from merlin.verification.tile_numerics import evaluate

    rule = {"rule": design.software["elementwise_mappings"][name]["semantics"]}
    return evaluate(design.numerics, rule, [np.broadcast_to(np.asarray(words, np.uint16), shape) for words in operands], shape)


def _literals(block):
    """The BF16 words of the numbers in a body."""
    found = [op.value.value.data for op in block.walk()
             if isinstance(op, arith.ConstantOp) and isinstance(op.value, builtin.FloatAttr)]
    return list(dict.fromkeys(_words(np.array(found, np.float32)).tolist()))


def _words(values):
    from merlin.verification.row_programs import _bits

    return np.asarray(_bits(values), np.uint16)


def reads(design, name, block):
    """What a vector operation of the design reads to compute a body, or None if it computes something else."""
    return computed_by(design, block, [name]).get(name)


def computed_by(design, block, names):
    """The vector operations among ``names`` that compute a body, each with what it reads for every operand: ``("operand",
    index)`` or ``("word", BF16 bits)``.

    The body and the operation get the same numbers: of both signs, above zero, and of the size of the literals in the body. In
    each group most results have to be within ``NEAR`` of each other: BF16 numbers are 2**-7 apart, and a device may truncate
    twice. Outliers may come from the ends of a table.
    """
    from merlin.verification.reference import ReferenceError, evaluate_lanes, storage_dtype

    literals, sources = _literals(block), [("operand", index) for index in range(len(block.args))]
    choices = {len(sources): list(permutations(sources))}
    if len(sources) == 1:
        choices[2] = [(sources[0],) * 2, *(pair for word in literals for pair in permutations((sources[0], ("word", word))))]
    rng = np.random.default_rng(0)
    sizes = [abs(value) for word in literals if 0 < abs(value := _value(word)) < np.inf]
    groups = np.stack([rng.normal(0, 2, (2, 64)), rng.uniform(0.25, 4, (2, 64)),
                       *(size * rng.uniform(-4, 4, (2, 64)) for size in sizes)], axis=1)
    numbers = _words(groups.astype(np.float32))
    try:
        body, = evaluate_lanes(block, [row.ravel().view(storage_dtype("bf16")) for row in numbers[:len(sources)]])
    except ReferenceError:
        return {}
    wanted = np.asarray(body, np.float32).reshape(-1, 64)
    known = np.isfinite(wanted)
    if not (known.sum(axis=1) >= 16).all():
        return {}

    def same(name, choice):
        words = [numbers[value] if kind == "operand" else value for kind, value in choice]
        result = _values(device_lanes(design, name, words, wanted.shape))
        with np.errstate(all="ignore"):
            near = np.abs(result - wanted) <= NEAR * np.abs(wanted)
        return ((near & known).sum(axis=1) >= 7 / 8 * known.sum(axis=1)).all()

    counts = vector_operations(design)
    found = {name: next((choice for choice in choices.get(counts[name], ()) if same(name, choice)), None) for name in names}
    return {name: choice for name, choice in found.items() if choice is not None}


def _values(words):
    return (np.asarray(words).astype(np.uint32) << 16).view(np.float32)


def _value(word):
    return float(_values(np.array([word]))[0])


def fits(design, name, shape):
    """Whether lanes of this shape lie in one tile of a vector operation."""
    row = design.software["elementwise_mappings"][name]
    return 0 < shape[0] <= row["max_rows"] and 0 < shape[1] <= row["columns"]


def mappings(design):
    """The element type of the result of each mapping that takes a float computation with a declared error limit."""
    found = {name: str(result) for name, (_, result, _) in formats(design).items()}
    found |= dict.fromkeys(vector_operations(design), str(builtin.bf16))
    return {name: result for name, result in found.items() if accepted_device_error(design, name) is not None}


def mapping(design, name, block):
    """Bind a body to a mapping of the design, and decode it."""
    found = recognize(block)
    if isinstance(found, FloatProduct):
        _require_product(design, name, found)
    elif name not in vector_operations(design) or not fits(design, name, found.shape) or reads(design, name, block) is None:
        raise InterfaceError("float lanes require a vector operation of the design that computes them, and one of its tiles")
    if accepted_device_error(design, name) is None:
        raise InterfaceError("a float computation requires an error limit that the design declares for its mapping")
    return found


def _require_product(design, name, product):
    row = _formats(design, name) if name in design.software["mappings"] else None
    if (row is None or tuple(map(str, row[:2])) != (product.operand, product.result)
            or product.transposed and not row[2]):
        raise InterfaceError("a float product requires a matmul mapping with its formats and its order of the weights")
