from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.compiler.discovery.finite_dot import finite_dot_candidates, finite_dot_graph
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.testgen.quantization.floating import capture


def test_real_quantized_capture_recognition_and_refusals(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    mapping, = (name for name in design.software["mappings"] if floating_recipe(design, name) is not None)
    report = capture(design, mapping, tmp_path / "capsule")
    assert report["checked_operand_bytes"] == 2048 and report["checked_result_words"] == 1024
    text = (tmp_path / "capsule/program.mlir").read_text()
    module = ir.parse(text)
    candidate, = finite_dot_candidates(design, module)
    assert candidate["status"] == "conditional" and candidate["k"] == 32
    graph = finite_dot_graph(design, module, candidate)
    assert '"equivalence.class"' in graph and "merlin.requires" in graph
    assert ir.print_generic(module) == ir.print_generic(ir.parse(text))
    for before, after in (('"arith.addf"', '"arith.subf"'),
                          ("static_offsets = array<i64: 0, 1>", "static_offsets = array<i64: 0, 0>"),
                          ("<none>", "<reassoc>")):
        changed = text.replace(before, after)
        assert changed != text
        parsed = ir.parse(changed)
        parsed.verify()
        assert not finite_dot_candidates(design, parsed)
        with raises(ValueError, contains="does not match"):
            finite_dot_graph(design, parsed, candidate)
