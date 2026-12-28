"""Expose the narrow factors of a floating matrix product, and the rounding of its sums.

A program widens its numbers before it multiplies them, and may move them in between, as in ``transpose(extf(w))`` or the
windows of a convolution. An array takes the narrow numbers themselves. Moves and casts commute, so the moves work on the
narrow numbers here and the casts follow directly in front of the product. If the sums are rounded once, after some more
moves, that rounding comes directly behind the product. The numbers stay the same, and the host moves fewer bytes.

This runs for the formats of the designs that declare an error limit for floating products. Other programs stay as they are.
A zero is the same in every format, so its format is ``ANYTHING``.
"""

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, TensorType
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.dialects.linalg.ops import FillOp, GenericOp, TransposeOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface.device_float import casts, formats, swaps
from merlin.compiler.interface.moves import copies, is_move
from merlin.compiler.normalize.canonical import eliminate_dead
from merlin.contracts.applications import accepted_device_error

ANYTHING = object()


def _positive_zero(value):
    owner = value.owner
    if not isinstance(owner, (tensor.SplatOp, FillOp)) or not isinstance(owner.operands[0].owner, arith.ConstantOp):
        return False
    attribute = owner.operands[0].owner.value
    return isinstance(attribute, FloatAttr) and str(attribute.value.data) == "0.0"


def _moved(op):
    """The tensors that a move reads. The others only give the shape of its result."""
    return op.inputs if copies(op) else op.operands[:1] if isinstance(op, TransposeOp) else op.operands


class _Factors:
    def __init__(self, element):
        self.element, self.known, self.made = element, {}, {}

    def widening(self, value):
        """The casts between narrow numbers and this tensor, ``ANYTHING`` for zeros, or None."""
        if value not in self.known:
            self.known[value] = self._widening(value)
        return self.known[value]

    def _widening(self, value):
        op = value.owner
        if value.type.element_type == self.element:
            return ()
        if _positive_zero(value):
            return ANYTHING
        if not isinstance(op, Operation):
            return None
        if (steps := casts(op, arith.ExtFOp)) is not None:
            before = self.widening(op.inputs[0])
            return None if before is None else before if before is ANYTHING else (*before, *steps)
        if not is_move(op):
            return None
        kinds = [self.widening(source) for source in _moved(op)]
        if any(kind is None for kind in kinds):
            return None
        found = [kind for kind in kinds if kind is not ANYTHING]
        types = {tuple(step.results[0].type for step in kind) for kind in found}
        return ANYTHING if not found else found[0] if len(types) == 1 else None

    def narrow(self, value, point):
        """The same numbers as a tensor of narrow ones."""
        op = value.owner
        if value.type.element_type == self.element:
            return value
        if value in self.made:
            return self.made[value]
        kind = TensorType(self.element, value.type.get_shape())
        if _positive_zero(value):
            zero = arith.ConstantOp(FloatAttr(0.0, self.element))
            new = [zero, tensor.SplatOp(zero.result, [], kind)]
        elif casts(op, arith.ExtFOp) is not None:
            self.made[value] = self.narrow(op.inputs[0], point)
            return self.made[value]
        else:
            new = _move(op, [self.narrow(source, point) for source in _moved(op)], kind)
        Rewriter.insert_op(new, point)
        self.made[value] = new[-1].results[0]
        return self.made[value]


def _move(op, sources, kind):
    """The same move for tensors of another element type."""
    if isinstance(op, TransposeOp):
        empty = tensor.EmptyOp([], kind)
        new = [empty, TransposeOp(sources[0], empty.tensor, op.permutation, kind)]
    elif copies(op):
        empty, block = tensor.EmptyOp([], kind), Block(arg_types=[kind.element_type] * 2)
        block.add_op(YieldOp(block.args[0]))
        new = [empty, GenericOp(sources, [empty.tensor], Region(block), op.indexing_maps, op.iterator_types, [kind])]
    else:
        new = [type(op).create(operands=sources, result_types=[kind], properties=dict(op.properties))]
    new[-1].attributes.update(op.attributes)
    return new


def _cast(source, steps, attributes):
    """One loop with all the casts."""
    shape, kind = source.type.get_shape(), steps[-1].results[0].type
    empty = tensor.EmptyOp([], TensorType(kind, shape))
    block = Block(arg_types=[source.type.element_type, kind])
    value = block.args[0]
    for step in steps:
        block.add_op(copy := type(step)(value, step.results[0].type))
        value = copy.results[0]
    block.add_op(YieldOp(value))
    maps = [AffineMapAttr(AffineMap.identity(len(shape)))] * 2
    loop = GenericOp([source], [empty.tensor], Region(block), maps,
                     [IteratorTypeAttr(IteratorType.PARALLEL)] * len(shape), [empty.tensor.type])
    loop.attributes.update(attributes)
    return [empty, loop]


def _expose_rounding(root, result):
    """Round the sums before the moves that read them. Returns whether it changed something."""
    value, path = root.results[0], []
    while len(uses := list(value.uses)) == 1:
        user = uses[0].operation
        steps = casts(user, arith.TruncFOp)
        if steps is not None:
            if len(steps) != 1 or steps[0].results[0].type != result or not path:
                return False
            new = _cast(root.results[0], steps, user.attributes)
            Rewriter.insert_op(new, InsertPoint.after(root))
            value = new[-1].results[0]
            for op in path:
                moved = _move(op, [value], TensorType(value.type.element_type, op.results[0].type.get_shape()))
                Rewriter.insert_op(moved, InsertPoint.before(op))
                value = moved[-1].results[0]
            user.results[0].replace_all_uses_with(value)
            return True
        if not is_move(user) or len(_moved(user)) != 1 or _moved(user)[0] is not value:
            return False
        path.append(user)
        value = user.results[0]
    return False


def expose_float_products(function, designs):
    """Returns how many products changed, the casts that must stay apart from other loops, and the transposes that a
    mapping takes together with the product."""
    accepted = dict.fromkeys(row for design in designs for name, row in formats(design).items()
                             if accepted_device_error(design, name) is not None)
    count, products, absorbed, factors = 0, [], [], {}
    for root in list(function.body.block.ops):
        if not ir.float_product(root):
            continue
        for operand, result, transposes in accepted:
            find = factors.setdefault(operand, _Factors(operand))
            steps = [find.widening(value) for value in root.inputs]
            if any(kind is None or kind is ANYTHING or not kind for kind in steps):
                continue
            changed = False
            for index, (value, kind) in enumerate(zip(list(root.inputs), steps, strict=True)):
                if casts(value.owner, arith.ExtFOp) is None or value.owner.inputs[0].type.element_type != find.element:
                    point = InsertPoint.before(root)
                    new = _cast(find.narrow(value, point), kind, root.attributes)
                    Rewriter.insert_op(new, point)
                    root.operands[index] = new[-1].results[0]
                    changed = True
            changed |= _expose_rounding(root, result)
            count += changed
            products.append(root)
            if transposes and swaps(transpose := root.inputs[1].owner.inputs[0].owner):
                absorbed.append(transpose)
            break
    if count:
        eliminate_dead(function)
    return count, {id(value.owner) for root in products for value in root.inputs}, {id(op) for op in absorbed}
