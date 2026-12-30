"""Jam adjacent output lanes of a strict host contraction into one scalar loop."""

from dataclasses import dataclass
from math import prod

from xdsl.dialects import arith, builtin, math, scf, tensor
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, MatmulOp, YieldOp
from xdsl.ir import Block, Operation, Region, SSAValue
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr, AffineMap
from xdsl.rewriter import Rewriter
from xdsl.traits import Pure


@dataclass(frozen=True)
class _Contraction:
    operation: GenericOp
    reduction: scf.ForOp
    shared: tensor.ExtractOp
    lane_load: tensor.ExtractOp
    updates: tuple[Operation, ...]
    index_ops: tuple[IndexOp, ...]
    constants: tuple[arith.ConstantOp, ...]
    epilogue: tuple[Operation, ...]
    yield_op: YieldOp
    extents: tuple[int, ...]


def _strict_dot(ops, lhs, rhs, accum) -> bool:
    if accum.type not in (builtin.f32, builtin.f64) or lhs.type != accum.type or rhs.type != accum.type:
        return False
    if len(ops) == 1 and isinstance(ops[0], math.FmaOp):
        return not ops[0].fastmath.data and tuple(ops[0].operands) == (lhs, rhs, accum)
    if len(ops) == 2 and isinstance(ops[0], arith.MulfOp) and isinstance(ops[1], arith.AddfOp):
        mul, add = ops
        return (not mul.fastmath.data and not add.fastmath.data and tuple(mul.operands) == (lhs, rhs)
                and tuple(add.operands) == (mul.result, accum))
    return False


def _matmul_shape(op: MatmulOp | GenericOp) -> tuple[int, int, int] | None:
    """Recognize a strict canonical M,N,K dot before deciding how to lower it."""
    if len(op.inputs) != 2 or len(op.outputs) != 1 or len(op.results) != 1 or not all(
            isinstance(arg.type, builtin.TensorType) and len(arg.type.get_shape()) == 2 for arg in op.operands):
        return None
    if isinstance(op, GenericOp) and (op.library_call or tuple(it.data for it in op.iterator_types)
                                     != (IteratorType.PARALLEL, IteratorType.PARALLEL, IteratorType.REDUCTION)):
        return None
    a, b, seed = op.operands
    m, k = a.type.get_shape()
    n = b.type.get_shape()[1]
    if (min(m, n, k) <= 0 or b.type.get_shape()[0] != k or seed.type.get_shape() != (m, n)
            or tuple(attr.data for attr in op.indexing_maps) != (
                AffineMap.from_callable(lambda i, j, r: (i, r)),
                AffineMap.from_callable(lambda i, j, r: (r, j)),
                AffineMap.from_callable(lambda i, j, r: (i, j)))):
        return None
    body = op.body.block
    *steps, end = body.ops
    if (not _strict_dot(steps, *body.args) or not isinstance(end, YieldOp)
            or tuple(end.operands) != (steps[-1].results[0],)):
        return None
    return m, n, k


def _expose_matmul(op: MatmulOp | GenericOp, k: int) -> None:
    """Expose the original multiply and add to lane blocking."""
    a, b, seed = op.operands
    body = op.body.block
    *steps, end = body.ops
    element = seed.type.element_type
    outer = Block(arg_types=[element])
    i, j = IndexOp(0), IndexOp(1)
    outer.add_ops([i, j])
    bounds = [_constant(outer, value) for value in (0, k, 1)]
    inner = Block(arg_types=[builtin.IndexType(), element])
    r, acc = inner.args
    left = tensor.ExtractOp(a, [i.result, r], element)
    right = tensor.ExtractOp(b, [r, j.result], element)
    inner.add_ops([left, right])
    mapper = dict(zip(body.args, (left.result, right.result, acc), strict=True))
    for step in steps:
        inner.add_op(step.clone(value_mapper=mapper))
    inner.add_op(scf.YieldOp(mapper[end.operands[0]]))
    loop = scf.ForOp(*bounds, [outer.args[0]], inner)
    outer.add_ops([loop, YieldOp(loop.res[0])])
    replacement = GenericOp([], [seed], Region(outer), [builtin.AffineMapAttr(AffineMap.identity(2))],
                            [IteratorTypeAttr(IteratorType.PARALLEL)] * 2, [seed.type])
    replacement.attributes.update(op.attributes)
    Rewriter.replace_op(op, replacement)


def _match(op: GenericOp) -> _Contraction | None:
    if (op.library_call or len(op.outputs) != 1 or len(op.results) != 1
            or not all(isinstance(arg.type, builtin.TensorType) for arg in op.operands)
            or any(iterator.data.value != "parallel" for iterator in op.iterator_types)):
        return None
    maps = [attr.data for attr in op.indexing_maps]
    output = maps[-1]
    shape = op.outputs[0].type.get_shape()
    if (not shape or any(extent < 1 for extent in shape) or not output.is_projected_permutation()
            or output.num_dims != len(shape) or len(output.results) != len(shape)
            or len(op.iterator_types) != len(shape)
            or not all(isinstance(expr, AffineDimExpr) for expr in output.results)
            or any(mapping.num_symbols or mapping.num_dims != len(shape) for mapping in maps)
            or any(not isinstance(expr, (AffineConstantExpr, AffineDimExpr))
                   for mapping in maps for expr in mapping.results)):
        return None
    if any(len(operand.type.get_shape()) != len(mapping.results)
           for operand, mapping in zip(op.operands, maps, strict=True)):
        return None
    extents = {dim.position: extent for dim, extent in zip(output.results, shape, strict=True)}
    for operand, mapping in zip(op.operands, maps, strict=True):
        for dim, extent in zip(mapping.results, operand.type.get_shape(), strict=True):
            if (isinstance(dim, AffineDimExpr) and extents[dim.position] != extent
                    or isinstance(dim, AffineConstantExpr) and not 0 <= dim.value < extent):
                return None
    lane_dim = output.results[-1].position
    body = tuple(op.body.block.ops)
    loops = [i for i, inner in enumerate(body) if isinstance(inner, scf.ForOp)]
    if len(loops) != 1 or not isinstance(body[-1], YieldOp):
        return None
    loop_index = loops[0]
    indices, loop, epilogue = body[:loop_index], body[loop_index], body[loop_index + 1:-1]
    if (any(not isinstance(index, (IndexOp, arith.ConstantOp)) for index in indices) or len(loop.iter_args) != 1
            or any(not inner.has_trait(Pure, value_if_unregistered=False) or inner.regions
                   for inner in epilogue)):
        return None
    index_ops = tuple(index for index in indices if isinstance(index, IndexOp))
    constants = tuple(index for index in indices if isinstance(index, arith.ConstantOp))
    if any(index.dim.value.data not in extents for index in index_ops):
        return None
    lane_indices = {index.result for index in index_ops if index.dim.value.data == lane_dim}
    if not lane_indices:
        return None
    reductions = tuple(loop.body.block.ops)
    if len(reductions) not in (4, 5):
        return None
    lhs, rhs, *updates, finish = reductions
    k, accum = loop.body.block.args
    if (not isinstance(lhs, tensor.ExtractOp) or not isinstance(rhs, tensor.ExtractOp)
            or not _strict_dot(updates, lhs.result, rhs.result, accum)
            or not isinstance(finish, scf.YieldOp) or tuple(finish.arguments) != (updates[-1].results[0],)
            or any(tuple(load.indices).count(k) != 1 for load in (lhs, rhs))
            or any(bound in lane_indices or bound in op.body.block.args for bound in (loop.lb, loop.ub, loop.step))):
        return None
    if not _bounded_accesses((lhs, rhs), loop, index_ops, extents):
        return None

    invariant, varying = (rhs, lhs) if lane_indices.intersection(lhs.indices) else (lhs, rhs)
    if (lane_indices.intersection(invariant.indices) or varying.indices[-1] not in lane_indices
            or lane_indices.intersection(varying.indices[:-1])):
        return None
    # Iterate output coordinates in storage order, even for a permuted iteration map.
    return _Contraction(op, loop, invariant, varying, tuple(updates), index_ops, constants, epilogue, body[-1], shape)


def _index_literal(value: SSAValue) -> int | None:
    constant = value.owner
    if isinstance(constant, arith.ConstantOp) and isinstance(constant.value, builtin.IntegerAttr):
        return constant.value.value.data
    return None


def _bounded_accesses(loads, loop, index_ops, extents) -> bool:
    lower, upper, step = (_index_literal(value) for value in (loop.lb, loop.ub, loop.step))
    if lower is None or upper is None or step is None or step <= 0 or not 0 <= lower < upper:
        return False
    ranges = {loop.body.block.args[0]: (lower, upper - 1)}
    ranges.update((index.result, (0, extents[index.dim.value.data] - 1)) for index in index_ops)
    for load in loads:
        shape = load.tensor.type.get_shape()
        if len(load.indices) != len(shape):
            return False
        for coordinate, extent in zip(load.indices, shape, strict=True):
            bounds = ranges.get(coordinate)
            if bounds is None:
                literal = _index_literal(coordinate)
                if literal is None:
                    return False
                bounds = (literal, literal)
            if not 0 <= bounds[0] <= bounds[1] < extent:
                return False
    return True


def _constant(block: Block, value: int) -> SSAValue:
    op = arith.ConstantOp.from_int_and_width(value, builtin.IndexType())
    block.add_op(op)
    return op.result


def _load_argument(block: Block, source: SSAValue, mapping, coordinates) -> SSAValue:
    indices = [coordinates[expr.position] if isinstance(expr, AffineDimExpr) else _constant(block, expr.value)
               for expr in mapping.results]
    read = tensor.ExtractOp(source, indices, source.type.element_type)
    block.add_op(read)
    return read.result


def _map_lane(block: Block, match: _Contraction, result, indices, constants) -> dict:
    op = match.operation
    output_map = op.indexing_maps.data[-1].data
    coordinates = {dim.position: index for dim, index in zip(output_map.results, indices, strict=True)}
    values = constants | {index.result: coordinates[index.dim.value.data] for index in match.index_ops}
    for arg, operand, indexing in zip(op.body.block.args, (*op.inputs, result), op.indexing_maps, strict=True):
        if arg.uses:
            values[arg] = _load_argument(block, operand, indexing.data, coordinates)
    return values


def _emit_group(block: Block, match: _Contraction, result, positions) -> SSAValue:
    reduction = match.reduction
    constants: dict = {}
    for constant in match.constants:
        block.add_op(constant.clone(value_mapper=constants))
    mappers = [_map_lane(block, match, result, indices, constants) for indices in positions]
    init = reduction.iter_args[0]
    initials = [mapper.get(init, init) for mapper in mappers]
    inner = Block(arg_types=[reduction.lb.type, *(value.type for value in initials)])
    old_k, old_acc = reduction.body.block.args
    shared = match.shared.clone(value_mapper=mappers[0] | {old_k: inner.args[0]})
    inner.add_op(shared)
    updates = []
    for mapper, accumulator in zip(mappers, inner.args[1:], strict=True):
        mapper = mapper | {old_k: inner.args[0], old_acc: accumulator, match.shared.result: shared.results[0]}
        inner.add_op(match.lane_load.clone(value_mapper=mapper))
        for op in match.updates:
            inner.add_op(op.clone(value_mapper=mapper))
        updates.append(mapper[match.updates[-1].results[0]])
    inner.add_op(scf.YieldOp(*updates))
    bounds = [mappers[0].get(value, value) for value in (reduction.lb, reduction.ub, reduction.step)]
    loop = scf.ForOp(*bounds, initials, inner)
    block.add_op(loop)
    for indices, mapper, value in zip(positions, mappers, loop.res, strict=True):
        mapper[reduction.res[0]] = value
        for epilogue in match.epilogue:
            block.add_op(epilogue.clone(value_mapper=mapper))
        scalar = match.yield_op.operands[0]
        insert = tensor.InsertOp(mapper.get(scalar, scalar), result, indices)
        block.add_op(insert)
        result = insert.result
    return result


def _block(match: _Contraction, lanes: int):
    wrapper = Block()
    zero, one, step = (_constant(wrapper, i) for i in (0, 1, lanes))
    extent = match.extents[-1]
    full = extent // lanes * lanes

    def nest(parent: Block, prefix, result) -> SSAValue:
        axis = len(prefix)
        body = Block(arg_types=[builtin.IndexType(), result.type])
        iv, destination = body.args
        if axis + 1 < len(match.extents):
            updated = nest(body, (*prefix, iv), destination)
            bounds = (zero, _constant(parent, match.extents[axis]), one)
        else:
            positions = [(*prefix, iv)]
            for lane in range(1, lanes):
                add = arith.AddiOp(iv, _constant(body, lane))
                body.add_op(add)
                positions.append((*prefix, add.result))
            updated = _emit_group(body, match, destination, positions)
            bounds = (zero, _constant(parent, full), step)
        body.add_op(scf.YieldOp(updated))
        loop = scf.ForOp(*bounds, [result], body)
        parent.add_op(loop)
        if axis + 1 == len(match.extents) and full != extent:
            tail = [(*prefix, _constant(parent, i)) for i in range(full, extent)]
            return _emit_group(parent, match, loop.res[0], tail)
        return loop.res[0]

    result = nest(wrapper, (), match.operation.outputs[0])
    result.owner.attributes.update(match.operation.attributes)
    Rewriter.replace_op(match.operation, tuple(wrapper.detach_op(op) for op in list(wrapper.ops)), [result])


@dataclass
class HostContractions:
    """Static work at strict floating-point sites recognized by the host pass."""

    sites: int = 0
    macs: int = 0
    max_width: int = 0
    blocked_sites: int = 0
    blocked_macs: int = 0

    def observe(self, shape: tuple[int, ...], depth: int, *, blocked: bool) -> None:
        work = prod(shape) * depth
        self.sites += 1
        self.macs += work
        self.max_width = max(self.max_width, shape[-1])
        if blocked:
            self.blocked_sites += 1
            self.blocked_macs += work


def block_host_contractions(function, *, lanes: int, stats: HostContractions | None = None) -> int:
    """Use at most `lanes` columns per group. Keep each output's reduction order and rounding."""
    if type(lanes) is not int or not 1 <= lanes <= 8:
        raise ValueError("host contraction lanes must be an integer from 1 to 8")
    if lanes == 1 and stats is None:
        return 0
    for op in tuple(function.body.block.ops):
        if isinstance(op, (MatmulOp, GenericOp)) and (shape := _matmul_shape(op)):
            m, n, k = shape
            if lanes > 1 and n > 1:
                _expose_matmul(op, k)
            elif stats is not None:
                stats.observe((m, n), k, blocked=False)

    blocked = 0
    for op in tuple(function.body.block.ops):
        if not isinstance(op, GenericOp) or (match := _match(op)) is None:
            continue
        width = min(lanes, match.extents[-1])
        if stats is not None:
            loop = match.reduction
            # _bounded_accesses proved nonempty, static bounds and a positive step.
            lo, hi, step = (_index_literal(v) for v in (loop.lb, loop.ub, loop.step))
            stats.observe(match.extents, (hi - lo + step - 1) // step, blocked=width > 1)
        if width > 1:
            _block(match, width)
            blocked += 1
    return blocked
