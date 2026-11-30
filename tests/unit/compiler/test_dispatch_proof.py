from copy import deepcopy
from pathlib import Path

import pytest
from xdsl.dialects import func
from xdsl.rewriter import Rewriter

from merlin.compiler.discovery import discover
from merlin.compiler.discovery.dispatch_proof import dispatch_certificate, dispatch_egraph, dispatch_evidence
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.testgen import generate_matmul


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
    assert {r["laws"][-1] for r in evidence["grouped_products"]} == {"row_stack", "batch_products"}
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
    assert sum(ir.op_name(op) == "merlin_iface.dispatch" for op in representatives[symbol].walk()) == 2
    assert '"merlin_iface.dispatch"' in graph
    assert graph.count('"equivalence.graph"') == len(entries)
    assert before == ir.print_generic(module)
    forged = deepcopy(report)
    forged["partitions"].append([0, 0])
    with pytest.raises(ValueError, match="overlapping"):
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
    assert '"merlin_iface.dispatch"' not in graph
    assert "outlined_partition0" not in graph
