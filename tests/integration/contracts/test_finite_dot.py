from pathlib import Path

import pytest

from merlin.compiler.discovery.finite_dot import finite_dot_candidates, finite_dot_graph
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.testgen.quantization.floating import capture


def test_ordered_fp8_reference_observes_rounding_order():
    import numpy as np

    from merlin.verification.design_reference import ordered_fp8

    fp8 = pytest.importorskip("ml_dtypes").float8_e4m3fn
    lhs = np.array([[16, 16, 16]], dtype=fp8).view(np.uint8)
    rhs = np.array([[16, 16], [1/16, -16], [-16, 1/16]], dtype=fp8).view(np.uint8)
    # 256 + 1 is a tie, whereas 256 - 256 + 1 is exact.
    np.testing.assert_array_equal(ordered_fp8(lhs, rhs), np.array([[0, 1]], np.float32), strict=True)
    for code in (1, 0x78):
        lhs[0, 0] = code
        with pytest.raises(ValueError, match="finite normals"):
            ordered_fp8(lhs, rhs)


def test_raw_application_operands_cover_the_declared_domain():
    import numpy as np

    from merlin.contracts.numerics.recipes import ordered_matrix_recipe
    from merlin.testgen.quantization.floating import ordered_inputs

    pytest.importorskip("ml_dtypes")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    recipe = ordered_matrix_recipe(design, "mxu0_matmul")
    assert ordered_matrix_recipe(design, "mxu1_matmul") is None
    shape = (35, 67, 39)
    a, b = ordered_inputs(shape, recipe, 0)
    assert (a.shape, b.shape) == ((35, 67), (67, 39))
    for panel, repeat, other in zip((a, b), ordered_inputs(shape, recipe, 0),
                                    ordered_inputs(shape, recipe, 56), strict=True):
        np.testing.assert_array_equal(panel, repeat, strict=True)
        assert not np.array_equal(panel, other)
        assert set(panel.view(np.uint8).ravel()) == set(range(8, 120)) | set(range(136, 248))


def test_ordered_application_regenerates_dispatches_from_the_design(tmp_path):
    import numpy as np

    pytest.importorskip("m2m.api")
    pytest.importorskip("ml_dtypes")
    from merlin.compiler.discovery import discover
    from merlin.testgen.quantization.floating import tiled_product
    from merlin.testgen.support import generate_support
    from merlin.verification.design_reference import ordered_fp8

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    application, = design.application["matmuls"]
    application.update(m=33, k=34, n=35, seed=57)
    root = tmp_path / "support"
    # This application crosses all three tile boundaries. A synthetic tail would duplicate it.
    case, = generate_support(design, root)["cases"]
    assert case["geometry"] == application["name"] and case["seed"] == 57
    folder = root / case["directory"]
    text = (folder / "program.mlir").read_text()
    with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
        a, b, expected = tensors["arg0"], tensors["arg1"], tensors["out0"]
    np.testing.assert_array_equal(expected, ordered_fp8(a, b), strict=True)
    plan, = discover(design, text)["conditional_matrices"]
    assert plan["logical_mnk"] == [33, 35, 34]
    assert plan["blocks"] == [[1, 1], [1, 2], [2, 1]]
    for block in plan["blocks"]:
        np.testing.assert_array_equal(tiled_product(plan, block, a, b), expected, strict=True)
    with pytest.raises(ValueError, match="accumulator limits"):
        tiled_product(plan, [2, 2], a, b)
    first = ordered_fp8(a[:, :32], b[:32])
    last = ordered_fp8(a[:, 32:], b[32:])
    for wrong in (first, last, first + last, ordered_fp8(a, np.hstack((b[:, :32], b[:, :3])))):
        assert not np.array_equal(expected, wrong)
    assert "conditional_matrices" not in discover(design, text.replace('"arith.addf"', '"arith.subf"', 1))
    conversion = design.reduction_policy(application["mapping"])["conversion_contract"]
    readout = conversion.pop("bf16_readout")
    assert "conditional_matrices" not in discover(design, text)
    conversion["bf16_readout"] = readout
    design.software["memories"]["vmem"].update(banks=1, bytes=design.tile_storage("mxu0_matmul")["bytes"]["vmem"])
    assert discover(design, text)["conditional_matrices"][0]["blocks"] == [[1, 1]]
    stages = design.software["mappings"]["mxu0_matmul"]["stages"]
    continuation = next(s["instruction"] for s in stages if s["role"] == "next_product")
    op = next(op for op in design.isa["instructions"] if op["id"] == continuation)
    op["compiler_use"] = {"policy": "forbidden", "reason": "continuation unavailable"}
    assert "conditional_matrices" not in discover(design, text)


def test_real_quantized_capture_recognition_and_refusals(tmp_path):
    pytest.importorskip("m2m")
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec")
    from merlin.contracts.virtual import virtual_tile_signatures
    mapping, = virtual_tile_signatures(design)
    report = capture(design, mapping, tmp_path / "capsule")
    assert report["checked_operand_bytes"] == 2048 and report["checked_result_words"] == 1024
    import numpy as np

    with np.load(tmp_path / "capsule/tensors.npz") as tensors:
        np.testing.assert_array_equal(tensors["result_bf16"][-1, -2:], [0, 0x3f80])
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
        with pytest.raises(ValueError, match="does not match"):
            finite_dot_graph(design, parsed, candidate)
