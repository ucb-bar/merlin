"""Prove ownership for a synchronous dense contraction in a host-driven loop."""

from dataclasses import dataclass

from xdsl.dialects import arith, builtin, math, scf, tensor
from xdsl.dialects.linalg.ops import FillOp, GenericOp, YieldOp
from xdsl.ir import BlockArgument
from xdsl.ir.affine import AffineMap
from xdsl.traits import Pure


def enclosing_loop(operation, entry):
    """Return an admitted lexical scope and its optional repeatable owner."""
    owner, loop = operation, None
    while owner.parent is not entry:
        block, parent = owner.parent, owner.parent_op()
        if block is None or len(block.parent.blocks) != 1:
            return False, None
        if isinstance(parent, scf.ForOp) and loop is None:
            loop = parent
        elif not isinstance(parent, scf.IfOp):
            return False, None
        owner = parent
    return True, loop


def eligible_loop(loop):
    step = loop.step.owner
    return (isinstance(loop.lb.type, builtin.IndexType) and not loop.attributes
            and isinstance(step, arith.ConstantOp) and isinstance(step.value, builtin.IntegerAttr)
            and step.value.value.data > 0)


def scalar(value):
    return isinstance(value.type, (builtin.IndexType, builtin.IntegerType, builtin.AnyFloat))


def dense_matrix(value):
    typ = value.type
    return (isinstance(typ, builtin.TensorType) and len(typ.get_shape()) == 2
            and all(size > 0 for size in typ.get_shape()) and isinstance(typ.encoding, builtin.NoneAttr))


def borrowed(value, entry):
    return isinstance(value, BlockArgument) and value.block is entry


def removable_loop_setup(operation, omitted):
    """Pure constructors that become dead when a raw dot is outlined."""
    return (isinstance(operation, (tensor.EmptyOp, tensor.SplatOp, FillOp))
            and all(all(use.operation in omitted for use in value.uses) for value in operation.results))


def pure_host_loop(loop, *, candidate, entry, outputs, extra=(), tensor_branch=None):
    """Check all remaining host work in the admitted loop and its branches."""
    special = (candidate, *extra)

    def check(block):
        omitted = set(special)
        for op in reversed(tuple(block.ops)):
            if op in special:
                continue
            if removable_loop_setup(op, omitted):
                omitted.add(op)
                continue
            if isinstance(op, scf.IfOp):
                if ((op is not tensor_branch and any(not scalar(value) for value in op.results))
                        or not all(check(region.block) for region in op.regions if region.blocks)):
                    return False
                continue
            if isinstance(op, tensor.ExtractOp):
                source = op.operands[0]
                if source not in outputs and not borrowed(source, entry):
                    return False
                continue
            if (not (isinstance(op, scf.YieldOp) or type(op).__module__ in (arith.__name__, math.__name__))
                    or any(not scalar(value) for value in (*op.operands, *op.results))):
                return False
        return True

    return check(loop.body.block)


@dataclass(frozen=True)
class Recurrence:
    loop: scf.ForOp
    port: int
    staging: GenericOp
    branch: scf.IfOp | None


def _only_use(value, operation, port):
    return {(use.operation, use.index) for use in value.uses} == {(operation, port)}


def _staging(value, carry, candidate, iv):
    op = value.owner
    if (not isinstance(op, GenericOp) or op.parent is not candidate.parent or not op.is_before_in_block(candidate)
            or tuple(op.inputs) != (carry,) or len(op.outputs) != 1 or tuple(op.results) != (value,)
            or value.type.get_shape() != carry.type.get_shape()
            or op.outputs[0].type != value.type or not isinstance(op.outputs[0].owner, tensor.EmptyOp)
            or not _only_use(op.outputs[0], op, 1) or len(op.body.blocks) != 1
            or not op.outputs[0].owner.is_before_in_block(op)
            or not isinstance(op.body.block.last_op, YieldOp)
            or list(op.body.block.arg_types) != [carry.type.element_type, value.type.element_type]
            or op.library_call is not None or op.attributes
            or [item.data for item in op.iterator_types] != ["parallel", "parallel"]
            or [item.data for item in op.indexing_maps] != [AffineMap.identity(2)] * 2):
        return None
    body = op.body.block
    allowed = {body.args[0], iv}
    for step in body.ops:
        if (any(v not in allowed for v in step.operands)
                or any(not scalar(v) for v in step.results) or step.regions
                or not (isinstance(step, YieldOp) or type(step).__module__ == arith.__name__ and step.has_trait(Pure))):
            return None
        allowed.update(step.results)
    return op


def recurrence(loop, candidate, entry, operands, outputs):
    """Accept only a single owned dense carry with an explicit total replacement."""
    if (len(operands) != 2 or len(outputs) != 1 or not all(dense_matrix(v) for v in (*operands, *outputs))
            or any(not isinstance(value.type, (builtin.IndexType, builtin.IntegerType))
                   for value in loop.iter_args if scalar(value))):
        return None
    ports = [index for index, value in enumerate(loop.iter_args) if not scalar(value)]
    if len(ports) != 1:
        return None
    port, = ports
    if len(loop.body.block.args) != len(loop.iter_args) + 1:
        return None
    seed, carry = loop.iter_args[port], loop.body.block.args[port + 1]
    staged, invariant = operands
    output, = outputs
    if (seed.type != carry.type or carry.type != output.type or not borrowed(seed, entry)
            or not borrowed(invariant, entry) or seed is invariant or not _only_use(staged, candidate, 0)):
        return None
    staging = _staging(staged, carry, candidate, loop.body.block.args[0])
    if staging is None:
        return None
    tail = loop.body.block.last_op
    if not isinstance(tail, scf.YieldOp):
        return None
    branch = candidate.parent_op() if isinstance(candidate.parent_op(), scf.IfOp) else None
    expected_uses = {(staging, 0)}
    extra = [staging, tail]
    if branch is None:
        if (candidate.parent is not loop.body.block or not candidate.is_before_in_block(tail)
                or not _only_use(output, tail, port)):
            return None
    else:
        if (branch.parent is not loop.body.block or not branch.false_region.blocks
                or not isinstance(taken := candidate.parent.last_op, scf.YieldOp)
                or not candidate.is_before_in_block(taken) or not branch.is_before_in_block(tail)):
            return None
        other = next(region.block.last_op for region in branch.regions if region.block is not candidate.parent)
        if (not isinstance(other, scf.YieldOp) or len(taken.arguments) != len(other.arguments)
                or len(branch.results) != len(taken.arguments)):
            return None
        indices = [index for index, value in enumerate(taken.arguments) if value is output]
        if len(indices) != 1:
            return None
        chosen, = indices
        if (other.arguments[chosen] is not carry or not _only_use(output, taken, chosen)
                or not _only_use(branch.results[chosen], tail, port)
                or any(not scalar(value) for i, value in enumerate(branch.results) if i != chosen)):
            return None
        expected_uses.add((other, chosen))
        extra.extend((taken, other))
    if {(use.operation, use.index) for use in carry.uses} != expected_uses:
        return None
    if not pure_host_loop(loop, candidate=candidate, entry=entry, outputs=(), extra=extra, tensor_branch=branch):
        return None
    return Recurrence(loop, port, staging, branch)
