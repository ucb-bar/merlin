from pathlib import Path

import pytest

pytest.importorskip("m2m")
from eqsat_convolution import capture
from merlin.compiler.discovery.padded_dot import padded_candidates
from merlin.compiler.frontend import ir
from merlin.compiler.global_opt.padded_dot import transform
from merlin.contracts import load_design


def test_padded_convolution_discovery_and_rewrite(tmp_path):
    capture(tmp_path)
    design = load_design(Path(__file__).resolve().parents[6] / "examples/designs/gemmini/spec")
    text = (tmp_path / "program.mlir").read_text()
    mapping, = design.software["mappings"]
    module = ir.parse(text)
    before = ir.print_generic(module)
    (candidate,) = padded_candidates(design, module)
    assert ir.print_generic(module) == before
    assert candidate["rule"] == "padded-dot"
    assert candidate["mapping"] == mapping
    assert candidate["reduction_order"] == ["channel", "kernel_row", "kernel_column"]
    proof = {key: value for key, value in candidate.items() if key != "rule"}
    for as_graph in (False, True):
        assert transform(design, text, mapping, as_graph=as_graph)[1] == [proof]
    wrong = text.replace("arith.extsi", "arith.extui")
    assert wrong != text and padded_candidates(design, ir.parse(wrong)) == []
    assert not transform(design, wrong, mapping)[1]

    # Packing creates ordinary dense tensors. An encoded result has a different type.
    encoded = text.replace("tensor<1x3x4x4xi32>", 'tensor<1x3x4x4xi32, "layout">')
    assert encoded != text
    encoded_module = ir.parse(encoded)
    encoded_module.verify()
    assert padded_candidates(design, encoded_module) == []

    # Every witness uses the source op index, even after an earlier rewrite adds ops.
    block = ir.entry_function(module).body.block
    root = list(block.ops)[candidate["op"]]
    block.insert_op_after(root.clone(), root)
    module.verify()
    repeated = padded_candidates(design, module)
    assert [match["op"] for match in repeated] == [candidate["op"], candidate["op"] + 1]
    _, proofs = transform(design, ir.print_generic(module), mapping)
    assert [{"rule": "padded-dot", **witness} for witness in proofs] == repeated
