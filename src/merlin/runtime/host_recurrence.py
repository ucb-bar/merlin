"""Bufferize checked tensor recurrence shapes using their original host dot."""

from xdsl.dialects import arith, func
from xdsl.dialects.linalg.ops import FillOp, GenericOp
from xdsl.ir import Operation
from xdsl.rewriter import Rewriter

from merlin.common.placed_ir import PLACEMENT
from merlin.compiler.frontend import ir
from merlin.compiler.placement.loop import eligible_loop, enclosing_loop, recurrence, removable_loop_setup
from merlin.runtime.device_calls import borrow_tensor, materialize_recurrence


def lower_tensor_recurrences(module, *, entry_symbol):
    """Preserve source arithmetic and make the tensor backedge buffer-equivalent."""
    entry = next((op for op in module.ops if isinstance(op, func.FuncOp)
                  and op.sym_name.data == entry_symbol and PLACEMENT not in op.attributes
                  and len(op.body.blocks) == 1), None)
    if entry is None:
        return 0
    count = 0
    for dot in tuple(entry.walk()):
        if (not isinstance(dot, GenericOp) or dot.library_call is not None
                or len(dot.body.blocks) != 1 or not ir.integer_contraction(dot)):
            continue
        scope, loop = enclosing_loop(dot, entry.body.block)
        if not scope or loop is None or not eligible_loop(loop):
            continue
        checked = recurrence(loop, dot, entry.body.block, dot.inputs, dot.results)
        if checked is None:
            continue
        _materialize(entry, dot, checked)
        count += 1
    return count


def _materialize(entry, dot, checked):
    lhs, rhs = dot.inputs
    block = dot.parent
    initializer = dot.outputs[0].owner

    def host_product(packed, raw):
        borrowed_rhs = borrow_tensor(rhs)
        zero = arith.ConstantOp.from_int_and_width(0, dot.results[0].type.element_type)
        init = FillOp([zero.result], [raw.results[0]], res=[])
        compute = GenericOp([packed.results[0], borrowed_rhs.results[0]], [raw.results[0]],
                            dot.body.clone(), dot.indexing_maps, dot.iterator_types, doc=dot.doc)
        return [borrowed_rhs, zero, init, compute]

    materialize_recurrence(entry, dot, lhs, checked, host_product)
    if initializer.parent is block and removable_loop_setup(initializer, ()):
        inputs = tuple(initializer.operands)
        Rewriter.erase_op(initializer)
        for value in inputs:
            previous = value.owner
            if isinstance(previous, Operation) and previous.parent is block and removable_loop_setup(previous, ()):
                Rewriter.erase_op(previous)
