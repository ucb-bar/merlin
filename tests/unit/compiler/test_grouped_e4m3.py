"""The paired quantizer proof survives cleanup and rejects mismatched ports."""

import pytest
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import ModuleOp, StringAttr, TensorType, bf16

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.grouped_e4m3 import match
from merlin.compiler.lower.quant.grouped_e4m3 import emit
from merlin.compiler.normalize.cse import eliminate_common
from merlin.compiler.pipeline import lower_prepared


@pytest.mark.parametrize("shape", [(2, 8), (64, 32)])
@pytest.mark.parametrize("rule", ["ref", "nc"])
def test_pair_before_and_after_cleanup(shape, rule):
    typ = TensorType(bf16, shape)
    fn = func.FuncOp("forward", ([typ], []))
    source = fn.args[0]
    ops, (codes, exponent) = emit(source, rule=rule)
    fn.function_type = fn.function_type.from_lists([typ], [exponent.type, codes.type])
    fn.body.block.add_ops((*ops, func.ReturnOp(exponent, codes)))
    for op in ops:
        op.attributes["prov.aten"] = StringAttr("observed")
    fn.verify()

    assert match(codes, exponent).rule == rule
    assert eliminate_common(fn) > 0
    found = match(codes, exponent)
    assert (found.source, found.codes, found.exponent, found.rule) == (source, codes, exponent, rule)
    assert found.operations[-1] is exponent.owner
    with pytest.raises(InterfaceError, match="differ"):
        match(codes, exponent, rules=("nc" if rule == "ref" else "ref",))


@pytest.mark.parametrize("rule", ["ref", "nc"])
def test_pair_after_lowering_shares_literals(rule):
    """Lowering states each literal once, so both loop bodies read literals of the function."""
    typ = TensorType(bf16, (2, 8))
    fn = func.FuncOp("forward", ([typ], []))
    ops, (codes, exponent) = emit(fn.args[0], rule=rule)
    fn.function_type = fn.function_type.from_lists([typ], [exponent.type, codes.type])
    fn.body.block.add_ops((*ops, func.ReturnOp(exponent, codes)))
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", ir.print_generic(ModuleOp([fn]))), [])

    block = ir.entry_function(ir.parse(lowered.text)).body.block
    exponent, codes = block.last_op.operands
    pack = codes.owner
    captured = list(dict.fromkeys(
        operand.owner for op in pack.body.walk() for operand in op.operands if operand.owner.parent is block))
    assert captured and all(isinstance(op, arith.ConstantOp) for op in captured)
    found = match(codes, exponent)
    assert (found.source, found.rule) == (block.args[0], rule)
    assert set(block.ops) == {*found.operations, block.last_op}
    with pytest.raises(InterfaceError, match="differ"):
        match(codes, exponent, rules=("nc" if rule == "ref" else "ref",))

    # The proof still reads every value: a changed literal, or a captured scalar that is not one, fails.
    literal = captured[0]
    value = literal.value
    literal.properties["value"] = arith.ConstantOp.from_int_and_width(value.value.data + 1, 32).value
    with pytest.raises(InterfaceError, match="differ"):
        match(codes, exponent)
    literal.properties["value"] = value
    scalar = arith.AddiOp(literal, literal)
    block.insert_op_after(scalar, literal)
    reader = next(op for op in pack.body.walk() if literal.result in op.operands)
    reader.operands[reader.operands.index(literal.result)] = scalar.result
    with pytest.raises(InterfaceError, match="capture"):
        match(codes, exponent)


def test_pair_rejects_duplicated_reduction_and_altered_scale():
    typ = TensorType(bf16, (4, 32))
    fn = func.FuncOp("forward", ([typ, typ], []))
    ops, (codes, exponent) = emit(fn.args[0], rule="ref")
    fn.body.block.add_ops(ops)
    for source in fn.args:
        other_ops, (_, unrelated) = emit(source, rule="ref")
        fn.body.block.add_ops(other_ops)
        with pytest.raises(InterfaceError, match="differ|one input"):
            match(codes, unrelated)

    scale = codes.owner.inputs[1].owner
    assert isinstance(scale, tensor.FromElementsOp)
    bias = scale.operands[0].owner.operands[1].owner
    assert isinstance(bias, arith.ConstantOp)
    bias.properties["value"] = arith.ConstantOp.from_int_and_width(126, 32).value
    with pytest.raises(InterfaceError, match="differ"):
        match(codes, exponent)
