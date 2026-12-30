"""Fuse a pointwise producer into its only pointwise consumer.

Both operations are all-parallel ``linalg.generic`` ops, so the fused op evaluates
the producer's scalar body and then the consumer's, element by element, with the
same operations in the same order: the rewrite is exact. A producer is fused only
when

* its single result has exactly one use, an input of the consumer indexed
  one-to-one, so producer iterations are never duplicated by broadcasting;
* its output indexing map is a permutation. Side inputs can use projections
  and constant zeros for singleton axes;
* a body that reads its producer coordinates with `linalg.index` stays
  materialized when fusion would change those coordinates;
* its body does not read its output (a pure map over its inputs);
* neither operation is a verifier anchor (``prov.int8_conversion``) or part of the
  single-use pointwise chain leaving a contraction, or a whole convolution's views. That chain is where a target
  may absorb the exit into its readout, so its boundaries are left to the target;
* both operations belong to the same region that a backend marked, or to none.

The fused op keeps the consumer's region identity and the absorbed operations'
``prov.op`` values in ``prov.fused``. An origin trace also keeps both ATen call lists.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from xdsl.dialects.builtin import AffineMapAttr, ArrayAttr, StringAttr
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineConstantExpr, AffineExpr, AffineMap
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface.moves import REGION

ANCHOR = "prov.int8_conversion"
#: Layouts a whole convolution's result may pass through on the way to its exit.
VIEWS = ("linalg.transpose", "tensor.collapse_shape", "tensor.expand_shape")


def _count(uses) -> int:
    return sum(1 for _ in uses)


def parallel(op: Operation) -> bool:
    return op.name == "linalg.generic" and all(i.data.value == "parallel" for i in op.iterator_types)


def contraction(op: Operation) -> bool:
    """A recognized integer or float contraction: an operation placement offers to units.

    Rewrites before placement keep every contraction in its recognized form. A layout
    transform leaves a permutation beside a contraction as its own operation instead of
    folding it into the contraction's indexing maps. Who performs that permutation is a
    target decision that the transforms cannot see: the unit running the contraction may
    read the operand permuted, a transpose or vector unit may run it, or the host does.
    Discovery and placement decide it from the design description. Recognizers match only
    the canonical form, so a folded permutation would hide the contraction from every unit.

    This rests on a cost heuristic, not a proof: a permutation moves each element of one
    tensor once, while a contraction performs M*N*K multiply-adds, so keeping the
    contraction placeable is worth more than removing the permutation, even when the host
    has to run it. A cost model that prices both would replace the rule.
    """
    return ir.integer_contraction(op) or ir.float_contraction(op)


def live_contractions(function: Any) -> Counter:
    """The contractions the function's results depend on, counted by ``prov.region_id``.

    A rewrite may leave an unused original until cleanup erases it, so only operations
    the returned values reach are counted. Contractions without a region id count under
    ``None``."""
    block = function.body.block
    found: Counter = Counter()
    seen: set[Operation] = set()
    pending = [block.last_op]
    while pending:
        op = pending.pop()
        if op in seen:
            continue
        seen.add(op)
        if contraction(op):
            region = op.attributes.get("prov.region_id")
            found[region.data if region is not None else None] += 1
        for inner in op.walk():
            pending.extend(v.owner for v in inner.operands
                           if isinstance(v.owner, Operation) and v.owner.parent is block)
    return found


def exit_chains(function: Any) -> set[int]:
    """Ids of the pointwise ops on the single-use chain leaving each contraction.

    The ops stay in the function while fusion runs, so their ids are not reused."""
    protected: set[int] = set()
    for op in function.body.block.ops:
        if not contraction(op):
            continue
        value, views = op.results[0], VIEWS if len(getattr(op, "iterator_types", ())) == 7 else ()
        while _count(value.uses) == 1:
            user = next(iter(value.uses)).operation
            if user.name not in views:
                if not parallel(user) or len(user.results) != 1 or id(user) in protected:
                    break
                protected.add(id(user))
            value = user.results[0]
    return protected


def _maps(op) -> list[AffineMap]:
    return [m.data for m in op.indexing_maps]


def _pointwise_read(mapping: AffineMap, value) -> bool:
    """Allow singleton axes kept by a broadcast, e.g. a channel bias at (0, c, 0, 0)."""
    if mapping.is_projected_permutation():
        return True
    if not mapping.is_projected_permutation(allow_zero_in_results=True):
        return False
    shape = value.type.get_shape()
    return all(shape[i] == 1 for i, expr in enumerate(mapping.results) if isinstance(expr, AffineConstantExpr))


def _fusable(producer: Operation, consumer: Operation, protected: set[int]) -> int | None:
    """The consumer input index the producer feeds, when the pair may be fused."""
    if not (parallel(producer) and parallel(consumer)) or len(producer.results) != 1 or len(producer.outputs) != 1:
        return None
    if any(ANCHOR in op.attributes or id(op) in protected for op in (producer, consumer)):
        return None
    if producer.attributes.get(REGION) != consumer.attributes.get(REGION):
        return None
    result = producer.results[0]
    if _count(result.uses) != 1:
        return None
    positions = [i for i, v in enumerate(consumer.inputs) if v is result]
    if len(positions) != 1 or any(v is result for v in consumer.outputs):
        return None
    p_maps, c_maps = _maps(producer), _maps(consumer)
    # Only side inputs may broadcast. The edge we remove must stay bijective.
    if any(len(m.results) != m.num_dims or not m.is_projected_permutation()
           for m in (p_maps[-1], c_maps[positions[0]])):
        return None
    for op, maps in ((producer, p_maps), (consumer, c_maps)):
        if not all(_pointwise_read(m, v) for m, v in zip(maps, op.inputs)):
            return None
        if not all(m.is_projected_permutation() for m in maps[len(op.inputs):]):
            return None
    if any(ir.op_name(op) == "linalg.index" for op in producer.body.walk()):
        producer_coordinates = p_maps[-1].inverse_permutation().compose(c_maps[positions[0]])
        if producer_coordinates != AffineMap.identity(producer_coordinates.num_dims):
            return None
    if producer.body.block.args[len(producer.inputs)].uses:
        return None
    return positions[0]


def _fuse(producer: GenericOp, consumer: GenericOp, j: int, trace_origins: bool) -> GenericOp:
    p_maps, c_maps = _maps(producer), _maps(consumer)
    to_producer = p_maps[-1].inverse_permutation().compose(c_maps[j])
    inputs = [*consumer.inputs[:j], *producer.inputs, *consumer.inputs[j + 1:]]
    maps = [*c_maps[:j], *(m.compose(to_producer) for m in p_maps[:-1]), *c_maps[j + 1:]]
    p_block, c_block = producer.body.block, consumer.body.block
    p_args, c_args = list(p_block.args), list(c_block.args)
    n_p = len(producer.inputs)
    block = Block(arg_types=[a.type for a in (*c_args[:j], *p_args[:n_p], *c_args[j + 1:])])
    mapper: dict = {}
    new_args = list(block.args)
    for k in range(n_p):
        mapper[p_args[k]] = new_args[j + k]
    for i, arg in enumerate(c_args):
        if i < j:
            mapper[arg] = new_args[i]
        elif i > j:
            mapper[arg] = new_args[i - 1 + n_p]
    for op in p_block.ops:
        if op.name == "linalg.yield":
            mapper[c_args[j]] = mapper.get(op.operands[0], op.operands[0])
            continue
        block.add_op(op.clone(value_mapper=mapper))
    for op in c_block.ops:
        block.add_op(op.clone(value_mapper=mapper))
    fused = GenericOp(inputs, list(consumer.outputs), Region(block), [AffineMapAttr(m) for m in maps],
                      consumer.iterator_types, [r.type for r in consumer.results])
    fused.attributes.update(consumer.attributes)
    absorbed = [*(a.data for a in producer.attributes.get("prov.fused", ArrayAttr([])).data),
                *([producer.attributes["prov.op"].data] if "prov.op" in producer.attributes else []),
                *(a.data for a in consumer.attributes.get("prov.fused", ArrayAttr([])).data)]
    if absorbed:
        fused.attributes["prov.fused"] = ArrayAttr([StringAttr(s) for s in absorbed])
    if trace_origins:
        original_sites = dict.fromkeys(
            site for part in (producer, consumer) for site in part.attributes.get("prov.original_sites", ())
        )
        if original_sites:
            fused.attributes["prov.original_sites"] = ArrayAttr(original_sites)
    return fused


def fuse_pointwise(function: Any, *, trace_origins=False, preserve=()) -> int:
    block = function.body.block
    protected = exit_chains(function) | set(preserve)
    count = 0
    for op in list(block.ops):
        if op.parent_block() is not block:
            continue
        current = op
        changed = True
        while changed:
            changed = False
            for value in list(current.inputs) if parallel(current) else ():
                producer = value.owner
                if not isinstance(producer, Operation):
                    continue
                j = _fusable(producer, current, protected)
                if j is None:
                    continue
                fused = _fuse(producer, current, j, trace_origins)
                Rewriter.insert_op(fused, InsertPoint.before(current))
                for old, new in zip(current.results, fused.results, strict=True):
                    old.replace_all_uses_with(new)
                Rewriter.erase_op(current)
                Rewriter.erase_op(producer)
                current, changed = fused, True
                count += 1
                break
    return count


def permuted_copy(op: Operation) -> GenericOp:
    """A transpose as a pointwise loop that reads its input permuted, which fusion can join with its neighbours."""
    order = list(op.permutation.get_values())
    source, rank = op.operands[0], len(order)
    block = Block(arg_types=[source.type.element_type, op.results[0].type.element_type])
    block.add_op(YieldOp(block.args[0]))
    read = AffineMap(rank, 0, tuple(AffineExpr.dimension(order.index(axis)) for axis in range(rank)))
    return GenericOp([source], [op.operands[1]], Region(block), [AffineMapAttr(read), AffineMapAttr(AffineMap.identity(rank))],
                     [IteratorTypeAttr(IteratorType.PARALLEL)] * rank, [op.results[0].type])


def read_constants(function: Any) -> int:
    """Read a tensor that repeats one constant as that constant, inside each pointwise loop over it."""
    count = 0
    for op in list(function.body.block.ops):
        while parallel(op) and _maps(op)[-1].is_projected_permutation() and (
                len(_maps(op)[-1].results) == _maps(op)[-1].num_dims) and (
                j := next((i for i, value in enumerate(op.inputs) if _repeated(value)), None)) is not None:
            tensor, rank = op.inputs[j], len(op.inputs[j].type.get_shape())
            block = Block(arg_types=[tensor.type.element_type])
            scalar = tensor.owner.operands[0].owner.clone()
            block.add_ops([scalar, YieldOp(scalar.results[0])])
            repeat = GenericOp([], [tensor], Region(block), [AffineMapAttr(AffineMap.identity(rank))],
                               op.iterator_types.data[:rank], [tensor.type])
            fused = _fuse(repeat, op, j, False)
            repeat.erase()
            Rewriter.replace_op(op, fused)
            op, count = fused, count + 1
    return count


def _repeated(value) -> bool:
    return (isinstance(value.owner, Operation) and value.owner.name == "tensor.splat"
            and isinstance(value.owner.operands[0].owner, Operation)
            and value.owner.operands[0].owner.name == "arith.constant")
