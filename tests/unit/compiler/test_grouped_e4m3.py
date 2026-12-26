"""The paired quantizer proof survives cleanup and rejects mismatched ports."""

import pytest
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import StringAttr, TensorType, bf16

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.grouped_e4m3 import match
from merlin.compiler.lower.quant.grouped_e4m3 import emit
from merlin.compiler.normalize.cse import eliminate_common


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
