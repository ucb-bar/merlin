from copy import deepcopy
from pathlib import Path

import pytest

from tests.assertions import raises
from xdsl.dialects import func
from xdsl.rewriter import Rewriter

from merlin.compiler.discovery import discover
from merlin.compiler.discovery.dispatch_proof import dispatch_certificate, dispatch_egraph, dispatch_evidence, prefix_certificate
from merlin.compiler.frontend import ir
from merlin.compiler.placement.outlined import PLACEMENT
from merlin.contracts import load_design
from merlin.testgen import generate_matmul


@pytest.mark.parametrize(("bound", "scaled"), [(127, True), (126, False)])
def test_integer_saturating_narrowing_matches_only_the_exact_readout(bound, scaled):
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.pipeline import lower_prepared
    from merlin.oot.grading.probe import matmul_program
    from merlin.oot.repository.forms import region_form

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = matmul_program(2, 3, 4).replace("-> tensor<2x4xi32>", "-> tensor<2x4xi8>", 1)
    source = source.replace("func.return %result : tensor<2x4xi32>", f"""
    %out = tensor.empty() : tensor<2x4xi8>
    %ret = linalg.generic {{indexing_maps = [affine_map<(m,n)->(m,n)>, affine_map<(m,n)->(m,n)>],
                            iterator_types = ["parallel", "parallel"]}}
        ins(%result : tensor<2x4xi32>) outs(%out : tensor<2x4xi8>) {{
    ^bb0(%v: i32, %unused: i8):
      %lo = arith.constant -128 : i32
      %hi = arith.constant {bound} : i32
      %floor = arith.maxsi %v, %lo : i32
      %cap = arith.minsi %floor, %hi : i32
      %byte = arith.trunci %cap : i32 to i8
      linalg.yield %byte : i8
    }} -> tensor<2x4xi8>
    func.return %ret : tensor<2x4xi8>""")
    found = discover(design, source, regions_only=True)
    assert [region_form(r) for r in found["regions"]] == (["dispatch", "dispatch_scale"] if scaled else ["dispatch"])

    placed = lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [design],
                            {"schema": "merlin.plan"})
    names = {op.name for op in ir.parse(placed.text).walk()}
    assert ("math.roundeven" in names) == scaled
    assert ("arith.trunci" in names) != scaled


def test_shared_products_and_partitions_have_source_bound_witnesses():
    spec = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    design = load_design(spec)
    module = ir.parse(generate_matmul(design, "partial_tiles")["program"])
    function = ir.entry_function(module)
    block = function.body.block
    product = next(op for op in block.ops if ir.integer_contraction(op))
    sibling = product.clone()
    block.insert_op_after(sibling, product)
    Rewriter.replace_op(block.last_op, func.ReturnOp(product.results[0], sibling.results[0]))
    function.update_function_type()
    module.verify()
    before = ir.print_generic(module)
    report = discover(design, module)
    evidence = dispatch_evidence(design, module, report)
    assert [r["definition"] for r in evidence["regions"]] == [f"region{i}" for i in range(len(report["regions"]))]
    assert len(evidence["partitions"]) == len(report["partitions"])
    assert {r["laws"][-1] for r in evidence["grouped_products"]} == {"row_stack", "column_stack", "batch_products"}
    retain = [r for r in evidence["regions"] if "immutable_read" in r["laws"]]
    assert retain and all(r["obligations"]["capacity"] for r in retain)
    assert dispatch_certificate(evidence).count("#print axioms ") == sum(map(len, evidence.values()))
    entries = {}
    graph = dispatch_egraph(design, module, report, entries=entries)
    assert set(entries) == {r["definition"] for rows in evidence.values() for r in rows}
    assert graph.count('"func.call_indirect"') == len(entries)
    # Both returned tensors come from one chosen function.
    assert graph.count('"equivalence.class"') == len(entries)
    representatives = {op.sym_name.data: op for op in ir.parse(graph).ops}
    singleton, = [j for j, selected in enumerate(report["partitions"]) if selected == [0]]
    def symbols(entry):
        return [r.properties["value"].root_reference.data for r in entry.walk() if ir.op_name(r) == "func.constant"]
    assert symbols(representatives[entries[f"partition{singleton}"]]) == symbols(representatives[entries["region0"]])
    combined = report["partitions"].index([0, 1])
    _, symbol = symbols(representatives[entries[f"partition{combined}"]])
    calls = [op.callee.root_reference.data for op in representatives[symbol].walk() if isinstance(op, func.CallOp)]
    assert len(set(calls)) == 2 and all(PLACEMENT in representatives[name].attributes for name in calls)
    assert graph.count('"equivalence.graph"') == len(entries)
    assert before == ir.print_generic(module)
    forged = deepcopy(report)
    forged["partitions"].append([0, 0])
    with raises(ValueError, contains="overlapping"):
        dispatch_evidence(design, module, forged)


def test_host_only_partition():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    module = ir.parse("module { func.func @identity(%x: i32) -> i32 { func.return %x : i32 } }")
    report = discover(design, module)
    evidence = dispatch_evidence(design, module, report)
    assert evidence["partitions"][0]["anchors"] == []
    assert "#print axioms partition0" in dispatch_certificate(evidence)
    # A collision with an incoming external symbol cannot redirect the certificate.
    module.body.block.add_op(func.FuncOp.external("candidate_partition0", [], []))
    from xdsl.dialects.builtin import StringAttr
    module.attributes["test.source_contract"] = StringAttr("keep")
    entries = {}
    graph = dispatch_egraph(design, module, report, entries=entries)
    assert ir.parse(graph).attributes["test.source_contract"].data == "keep"
    assert entries == {"partition0": "candidate_partition0_"}
    assert graph.count('"equivalence.class"') == 1
    assert graph.count('"func.constant"') == 1
    assert PLACEMENT not in graph
    assert "outlined_partition0" not in graph


def test_prefix_certificate_preserves_panel_and_accumulator_domains():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    proof = prefix_certificate(design, "matmul", smaller_k=15, larger_k=64)
    assert "exactPrefix 64 128 32" in proof
    assert "exactPrefix 16 128 20" in proof
    assert "theorem wholeReduction : ExactPrefix 15 128 32" in proof
    assert "theorem partialReduction : ExactPrefix 15 128 20" in proof
    with raises(ValueError, contains="positive reduction lengths"):
        prefix_certificate(design, "matmul", smaller_k=64, larger_k=15)
    with raises(ValueError, contains="no bounded signed dot derivation"):
        prefix_certificate(design, "matmul", smaller_k=15, larger_k=131072)


def test_outlining_keeps_the_exact_column_scales_across_literal_forms():
    from xdsl.dialects import arith, tensor
    from xdsl.dialects.builtin import FloatAttr, ModuleOp, StringAttr, TensorType, f32, i8
    from xdsl.ir import Block, Region
    from xdsl.rewriter import InsertPoint

    from merlin.compiler.interface.materialize import _column_constant, _dispatch
    from merlin.compiler.interface.structured import scaled_readout, signed_dot
    from merlin.compiler.placement.outlined import dispatches
    from merlin.contracts.numerics.readout import GroupedScale

    block = Block(arg_types=[TensorType(i8, (3, 5)), TensorType(i8, (5, 6)), TensorType(f32, (2,))])
    lhs, rhs, dynamic = block.args
    scales = GroupedScale(2, (0.25, 0.5, 0.125))
    result = signed_dot(block, lhs, rhs)
    scaled = scaled_readout(block, result, scales)
    original = scaled.owner.inputs[1].owner
    parts = []
    for gain in scales.values:
        literal = arith.ConstantOp(FloatAttr(gain, f32))
        part = tensor.SplatOp(literal.result, [], dynamic.type)
        Rewriter.insert_op([literal, part], InsertPoint.before(original))
        parts.append(part.result)
    joined = tensor.ConcatOp(parts, 0, original.result.type)
    joined.attributes["prov.op"] = StringAttr("cat")
    Rewriter.replace_op(original, joined)
    region = {"parameters": {}, "mapping": "dot", "original_sites": ["projection"]}
    module = ModuleOp([])
    call = _dispatch(module, "unit", region, ["projection"], [(lhs, rhs, None, ["scale"], scales, None)],
                     [scaled], [scaled.type], [result.owner, scaled.owner], {}, None, None)
    block.add_ops([call, func.ReturnOp(*call.results)])
    module.body.block.add_op(func.FuncOp("forward", (block.arg_types, call.result_types), Region(block)))
    module.verify()
    dispatch, = dispatches(module)
    assert dispatch.projections()[0].scale == scales
    assert not any(isinstance(op, tensor.ConcatOp) for op in dispatch.function.walk())
    field = next(op for op in dispatch.function.walk() if "prov.op" in op.attributes)
    assert isinstance(field, arith.ConstantOp)
    assert tuple(field.value.get_values()) == tuple(scales.at(i) for i in range(6))
    # A partially dynamic column vector must stay a runtime value.
    mixed = tensor.ConcatOp([parts[0], dynamic, parts[2]], 0, joined.result.type)
    assert _column_constant(mixed.result) is None
