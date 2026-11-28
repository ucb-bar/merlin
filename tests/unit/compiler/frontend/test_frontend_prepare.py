"""Preparing captured programs: rules, quant_ext lowering and refusals."""

import pytest
from conftest import FIXTURES

from merlin.compiler.frontend import FrontendRefusal, ir, open_bundle, prepare
from merlin.compiler.frontend.quant import QUANTIZE, is_lowered_quantize


def _errors(refusal):
    return {(f.rule, f.stage) for f in refusal.findings if f.severity == "E"}


def test_fp32_program_is_prepared_unchanged():
    (program,) = prepare(open_bundle(FIXTURES / "fp32"))
    assert program.rewrites == {"quantize_per_tensor": 0}
    assert program.prepared_text == program.received_text
    assert not [f for f in program.findings if f.severity == "E"]
    assert program.census["prepared"]["integer_contractions"] == 0


def test_int8_program_lowers_every_quantize_and_keeps_contractions():
    bundle = open_bundle(FIXTURES / "int8")
    (program,) = prepare(bundle)
    received, prepared = program.census["received"], program.census["prepared"]
    record = bundle.programs[0].record["quantization"]
    assert program.rewrites["quantize_per_tensor"] == received["quantize_ops"] > 0
    assert prepared["quantize_ops"] == 0 and "builtin.unregistered" not in prepared["op_counts"]
    assert received["integer_contractions"] == prepared["integer_contractions"] == record["integerized"]
    assert not [f for f in program.findings if f.rule in ("C17", "C19")]  # provenance kept, no dead arguments
    lowered = [op for op in program.module.walk() if is_lowered_quantize(op)]
    assert len(lowered) == received["quantize_ops"]
    assert all("prov.region_id" in op.attributes for op in lowered)
    # printing is a fixed point and preparation is deterministic
    assert ir.print_generic(ir.parse(program.prepared_text)) == program.prepared_text
    (again,) = prepare(bundle)
    assert again.prepared_text == program.prepared_text


def test_unrecorded_edit_is_refused(bundle_copy):
    root, rewrite = bundle_copy("fp32")
    rewrite("model.mlir", lambda text: text + "\n", rehash=False)
    with pytest.raises(Exception, match="model.mlir differs"):
        prepare(open_bundle(root))


def _insert_call(module):
    from xdsl.dialects.func import CallOp, FuncOp

    function = ir.entry_function(module)
    module.body.block.insert_op_before(FuncOp.external("helper", [], []), function)
    block = function.body.block
    block.insert_op_before(CallOp("helper", [], []), block.last_op)


def _insert_bool_sitofp(module):
    from xdsl.dialects.arith import ConstantOp, SIToFPOp
    from xdsl.dialects.builtin import BoolAttr, f32

    block = ir.entry_function(module).body.block
    flag = ConstantOp(BoolAttr.from_bool(True))
    block.insert_op_before(flag, block.first_op)
    block.insert_op_after(SIToFPOp(flag.result, f32), flag)


def _insert_bf16_tensor(module):
    from xdsl.dialects.builtin import TensorType, bf16
    from xdsl.dialects.tensor import EmptyOp

    block = ir.entry_function(module).body.block
    block.insert_op_before(EmptyOp([], TensorType(bf16, [2])), block.first_op)


@pytest.mark.parametrize("rule,mutate", [("C02", _insert_call), ("C15", _insert_bool_sitofp),
                                         ("C06", _insert_bf16_tensor)])
def test_rule_violations_are_refused(bundle_copy, rule, mutate):
    root, rewrite = bundle_copy("fp32")

    def change(text):
        module = ir.parse(text)
        mutate(module)
        return ir.print_generic(module)

    rewrite("model.mlir", change)
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert (rule, "received") in _errors(error.value)


def test_quantize_outside_admitted_bounds_is_refused(bundle_copy):
    root, rewrite = bundle_copy("int8")
    rewrite("model.mlir", lambda t: t.replace("quant_min = -128 : i64", "quant_min = -129 : i64", 1))
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert ("C12", "received") in _errors(error.value)


def test_integer_contraction_count_must_match_capture(bundle_copy):
    import json

    root, _ = bundle_copy("int8")
    manifest = json.loads((root / "bundle.json").read_text())
    manifest["programs"][0]["quantization"]["integer_contractions"] += 1
    (root / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert ("C10", "received") in _errors(error.value)


def test_noncanonical_integer_contraction_is_refused(bundle_copy):
    root, rewrite = bundle_copy("int8")
    # swap the accumulate for a subtraction in the first integer contraction body
    rewrite("model.mlir", lambda t: t.replace('"arith.addi"(%', '"arith.subi"(%', 1))
    with pytest.raises(FrontendRefusal) as error:
        prepare(open_bundle(root))
    assert {("C09", "received"), ("C10", "received")} & _errors(error.value)


def test_quantize_admission_reads_the_received_op():
    module = ir.parse((FIXTURES / "int8" / "programs" / "forward" / "model.mlir").read_text())
    quantizes = [op for op in module.walk() if ir.op_name(op) == QUANTIZE]
    from merlin.compiler.frontend.quant import admission_problems

    assert quantizes and all(admission_problems(op) == [] for op in quantizes)
