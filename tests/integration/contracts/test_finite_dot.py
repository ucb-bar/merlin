from pathlib import Path

import pytest

from merlin.compiler.discovery.finite_dot import finite_dot_candidates, finite_dot_graph
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.testgen.float_quant import capture


def test_real_quantized_capture_recognition_and_refusals(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    from merlin.contracts.virtual import virtual_tile_signatures
    mapping, = virtual_tile_signatures(design)
    report = capture(design, mapping, tmp_path / "capsule")
    assert report["checked_operand_bytes"] == 2048 and report["checked_result_words"] == 1024
    text = (tmp_path / "capsule/program.mlir").read_text()
    module = ir.parse(text)
    candidate, = finite_dot_candidates(design, module)
    assert candidate["status"] == "conditional" and candidate["k"] == 32
    graph = finite_dot_graph(design, module, candidate)
    assert '"equivalence.class"' in graph and "merlin.requires" in graph
    assert ir.print_generic(module) == ir.print_generic(ir.parse(text))
    from xdsl.dialects import func
    from xdsl.rewriter import Rewriter

    from merlin.compiler.discovery.finite_projection import result_bindings

    assert result_bindings(module, candidate) == ["lhs_fp8", "rhs_fp8", "result_bf16"]
    function = ir.entry_function(module)
    ret = function.body.block.last_op
    Rewriter.replace_op(ret, func.ReturnOp(*ret.operands, function.args[0]))
    function.update_function_type()
    module.verify()
    with pytest.raises(ValueError, match="every public result"):
        result_bindings(module, candidate)
    for before, after in (('"arith.addf"', '"arith.subf"'),
                          ("static_offsets = array<i64: 0, 1>", "static_offsets = array<i64: 0, 0>"),
                          ("<none>", "<reassoc>")):
        changed = text.replace(before, after)
        assert changed != text
        parsed = ir.parse(changed)
        parsed.verify()
        assert not finite_dot_candidates(design, parsed)
        with pytest.raises(ValueError, match="does not match"):
            finite_dot_graph(design, parsed, candidate)
