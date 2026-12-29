"""Static moves of one element type into tiles, read as the source element that each result element copies."""

from dataclasses import dataclass
from hashlib import sha256
from math import prod

import numpy as np
from xdsl.dialects import arith, builtin, func, tensor
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from . import InterfaceError

REGION = "merlin.region"  # The operations of one computation that a backend chose, until it is placed.
SETUP = (arith.ConstantOp, tensor.SplatOp, tensor.EmptyOp)
VIEWS = (tensor.CollapseShapeOp, tensor.ExpandShapeOp, tensor.ExtractSliceOp, tensor.InsertSliceOp, tensor.ConcatOp,
         TransposeOp)
LAST = (1 << 31) - 1  # The digest holds each number as a signed four-byte integer.


@dataclass(frozen=True)
class Moves:
    element: str
    inputs: tuple[tuple[int, ...], ...]
    results: tuple[tuple[int, ...], ...]
    sha256: str  # of the types, and of the numbers that trace gives every result, as little-endian i32


def _yields_input(block):
    return (len(block.ops) == 1 and isinstance(block.last_op, YieldOp)
            and tuple(block.last_op.operands) == (block.args[0],))


def copies(op):
    """A generic that yields its one input unchanged reads it at the coordinates of its affine map."""
    return (isinstance(op, GenericOp) and op.library_call is None and len(op.inputs) == len(op.outputs) == 1
            and len(op.results) == 1 and _yields_input(op.body.block)
            and all(kind.data.value == "parallel" for kind in op.iterator_types)
            and op.indexing_maps.data[1].data == AffineMap.identity(len(op.iterator_types)))


def casts(op, kind) -> bool:
    """Whether ``op`` applies only the scalar cast ``kind`` to each element."""
    if not isinstance(op, GenericOp) or len(op.inputs) != 1 or len(op.body.block.ops) != 2:
        return False
    cast, end = op.body.block.ops
    return (isinstance(cast, kind) and cast.operands[0] is op.body.block.args[0]
            and list(end.operands) == list(cast.results)
            and all(attr.data == AffineMap.identity(len(op.iterator_types)) for attr in op.indexing_maps))


def cast_loop(source, kind, element, attributes=None):
    """A loop that casts every element, and its empty output."""
    shape = source.type.get_shape()
    empty = tensor.EmptyOp([], builtin.TensorType(element, shape))
    block = Block(arg_types=[source.type.element_type, element])
    block.add_ops([cast := kind(block.args[0], element), YieldOp(cast.result)])
    loop = GenericOp([source], [empty.tensor], Region(block), [builtin.AffineMapAttr(AffineMap.identity(len(shape)))] * 2,
                     [IteratorTypeAttr.parallel()] * len(shape), [empty.tensor.type])
    loop.attributes.update(attributes or {})
    return [empty, loop]


def swaps(op) -> bool:
    """Whether ``op`` transposes the last two axes."""
    order = list(op.permutation.get_values()) if isinstance(op, TransposeOp) else []
    return len(order) >= 2 and order == [*range(len(order) - 2), len(order) - 1, len(order) - 2]


def is_move(op):
    view = _yields_input(op.regions[0].block) if isinstance(op, TransposeOp) else isinstance(op, VIEWS)
    return (view or copies(op)) and all(
        isinstance(value.type, builtin.TensorType) and value.type.has_static_shape()
        and value.type.element_type == op.results[0].type.element_type for value in (*op.operands, *op.results))


def _setup(op, env):
    shape = op.results[0].type.get_shape() if isinstance(op.results[0].type, builtin.TensorType) else ()
    if isinstance(op, tensor.EmptyOp):
        return np.full(shape, -1)
    if isinstance(op, tensor.SplatOp):
        return np.full(shape, env[id(op.operands[0])])
    words = op.value.get_values() if isinstance(op.value, builtin.DenseIntOrFPElementsAttr) else [op.value.value.data]
    if any(str(float(word)) != "0.0" for word in words):
        raise InterfaceError("a static move fills only with positive zero")
    return np.zeros(shape, np.int64)


def _copy(op, source):
    shape = op.results[0].type.get_shape()
    dims = np.indices(shape)
    index = tuple(np.broadcast_to(expr.eval(dims, ()), shape) for expr in op.indexing_maps.data[0].data.results)
    if len(index) != source.ndim or any(part.min() < 0 or part.max() >= size
                                       for part, size in zip(index, source.shape, strict=True)):
        raise InterfaceError("a static move reads outside its source")
    return np.broadcast_to(source[index], shape)  # an empty map reads one element for the whole result


def trace(block):
    """For each result, number the source element that every element copies.

    The elements of all inputs are numbered from 1, in order. Zero stands for a constant positive zero.
    """
    from merlin.verification.reference import ReferenceError, evaluate_op

    if not isinstance(block.last_op, func.ReturnOp) or not block.args:
        raise InterfaceError("static moves need an input and a return")
    if any(not isinstance(value.type, builtin.TensorType) or not value.type.has_static_shape()
           or value.type.encoding != builtin.NoneAttr() for value in (*block.args, *block.last_op.operands)):
        raise InterfaceError("static moves take and return dense tensors of static shape")
    element = block.args[0].type.element_type
    if any(getattr(value.type, "element_type", value.type) != element
           for value in (*block.args, *(value for op in block.walk() for value in (
               *op.results, *(arg for region in op.regions for arg in region.block.args))))):
        raise InterfaceError("static moves keep one element type")
    if sum(prod(value.type.get_shape()) for value in block.args) > LAST:
        raise InterfaceError("static moves number their source elements in four bytes")
    env, first = {}, 1
    for value in block.args:
        shape = value.type.get_shape()
        env[id(value)] = np.arange(first, first + prod(shape)).reshape(shape)
        first += prod(shape)
    for op in block.ops:
        if op is block.last_op:
            break
        if isinstance(op, SETUP):
            env[id(op.results[0])] = _setup(op, env)
            continue
        if not is_move(op):
            raise InterfaceError(f"{op.name} is not a static move")
        if min(getattr(getattr(op, "static_offsets", None), "get_values", tuple)(), default=0) < 0:
            raise InterfaceError(f"{op.name} is not a static move: it has a negative or dynamic offset")
        try:
            env[id(op.results[0])] = _copy(op, env[id(op.inputs[0])]) if copies(op) else evaluate_op(op, env)[0]
        except (ReferenceError, ValueError) as error:
            raise InterfaceError(f"{op.name} is not a static move: {error}") from error
    maps = [env[id(value)] for value in block.last_op.operands]
    if not maps or any((numbers < 0).any() for numbers in maps):
        raise InterfaceError("a static move returns elements that nothing wrote")
    return maps


def recognize(block):
    maps = trace(block)
    types = (str(block.args[0].type.element_type), tuple(tuple(value.type.get_shape()) for value in block.args),
             tuple(numbers.shape for numbers in maps))
    digest = sha256(repr(types).encode() + b"".join(numbers.astype("<i4").tobytes() for numbers in maps))
    return Moves(*types, digest.hexdigest())


def mapping(design, name, moves):
    """Bind the moves to a declaration of the design."""
    from .tiles import _element

    declared = design.software.get("move_mappings", {}).get(name)
    if declared is None:
        raise InterfaceError("a move dispatch requires a declared move mapping")
    for key in declared["formats"]:
        try:
            element = _element(design.numerics["formats"][key])
        except InterfaceError:
            continue  # An unrepresentable format cannot match or invalidate a different declared type.
        if moves.element == str(element):
            break
    else:
        raise InterfaceError("the element type of the moves is not declared by the mapping")
    if any(shape != tuple(declared["tile"]) for shape in moves.results):
        raise InterfaceError("a move dispatch returns complete tiles of its mapping")
