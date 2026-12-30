import json
from copy import deepcopy
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts.structure import component_specs
from merlin.compiler.discovery import discover
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import generate_machine
from merlin.contracts.dialects.machine_check import check
from merlin.contracts.numerics.readout import evaluate, recipe
from merlin.testgen import generate_matmul
from merlin.testgen.support.dispatch import placement_space

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


@pytest.fixture
def design():
    return load_design(DESIGNS / "gemmini/spec")


@pytest.mark.parametrize("spec", component_specs(DESIGNS), ids=lambda p: p.parent.name)
def test_machine_floor(tmp_path, spec):
    design = load_design(spec)
    count = len(design.isa["instructions"])
    dest = tmp_path / design.name
    generate_machine(design, dest)
    summary = check(dest)
    assert summary["modes"] == count
    modes = design.isa["instructions"]
    if all(m["mask"] == (1 << m["width"]) - 1 and not m.get("payloads") for m in modes):
        from merlin.contracts.isa import decode

        assert summary["operations"] == count
        assert summary["accepted_boundaries"] == summary["rejected_boundaries"] == 0
        words = {m["match"]: m["id"] for m in modes}
        for mode in modes:
            assert decode(modes, mode["match"]) == (mode["id"], {})
            for bit in range(mode["width"]):
                changed = mode["match"] ^ (1 << bit)
                if changed in words:
                    assert decode(modes, changed) == (words[changed], {})
                else:
                    with pytest.raises(ValueError, match="no instruction"):
                        decode(modes, changed)
    else:
        assert summary["accepted_boundaries"] > count
        assert summary["rejected_boundaries"] > count


def test_readouts_round_scaled_values_and_derive_the_matmul_recipe(design):
    assert [
        evaluate(design, "scaled", v, scale=0.5) for v in (-259, -3, -1, 1, 3, 255)
    ] == [-128, -2, 0, 0, 2, 127]
    assert evaluate(design, "raw", 2**31 - 1) == 2**31 - 1
    derived = recipe(design, "matmul", calibration_count=8)
    assert derived["weight"]["channels_per_scale"] == 16
    assert derived["epilogue"]["requant"]["rounding"] == "half_even"
    integer = recipe(design, "matmul", calibration_count=8, integer_interlayer=True)
    assert integer["families"] == ["contraction", "operand_sum", "window_mean"]
    assert integer["interlayer"]["rectified_zero"] == integer["epilogue"]["requant"]["clamp"][0]
    with raises(ValueError, contains="narrowing readout"):
        recipe(design, "matmul", calibration_count=8, integer_interlayer=True, quant_format="W4A4")
    broken = deepcopy(design)
    broken.software["readout_bindings"]["matmul"]["scaled"]["scale"][3] = "not_a_scale"
    with raises(ValueError, contains="field"):
        broken.validate()


def test_legal_partitions(design):
    source = generate_matmul(design, "partial_tiles")["program"]
    assert discover(design, source)["partitions"] == [[], [0]]
    truncated = discover(design, source, limit=1)
    assert not truncated["complete_for_rules"]
    truncated_space = placement_space(source, truncated)
    assert truncated_space["illustrative_partition"] == []
    assert any(op["placement"] == "host_by_choice" for op in truncated_space["operations"])
    wrong = deepcopy(design)
    wrong.numerics["functions"]["readout"]["expression"] = ["const", 0]
    assert not discover(wrong, source)["regions"]
    with raises(ValueError, contains="W8A8"):
        recipe(wrong, "matmul", calibration_count=8)


def test_raw_integer_tile_uses_the_same_arithmetic_guard_as_discovery(design, tmp_path):
    from merlin.contracts.dialects.tile_runner import run
    from merlin.contracts.dialects.virtual import virtual_files

    root = tmp_path / "oot"
    generate_machine(design, root)
    m, n, k = design.software["mappings"]["matmul"]["tile"]
    value = run(root, root / "tests/tile/matmul.mlir", "matmul", bytes([128]) * (m*k), bytes([127]) * (k*n))
    assert value == (-128 * 127 * k).to_bytes(4, "little", signed=True) * (m*n)
    wrong = deepcopy(design)
    wrong.numerics["functions"]["readout"]["expression"] = ["const", 0]
    assert not virtual_files(wrong)


def test_fused_readout(design):
    source = generate_matmul(design, "three_panels")["program"]
    shape = "tensor<16x16xi32>"
    narrow = "tensor<16x16xi8>"
    source = source.replace("-> " + shape + " {", "-> " + narrow + " {", 1)
    source = source.replace(
        "    func.return %result : " + shape,
        """
    %out = tensor.empty() : tensor<16x16xi8>
    %q = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>,affine_map<(i,j)->(i,j)>],
      iterator_types = ["parallel","parallel"]
    } ins(%result : tensor<16x16xi32>) outs(%out : tensor<16x16xi8>) {
    ^bb0(%v:i32, %unused:i8):
      %scale = arith.constant 0.5 : f32
      %lo = arith.constant -128.0 : f32
      %hi = arith.constant 127.0 : f32
      %f = arith.sitofp %v : i32 to f32
      %s = arith.mulf %f, %scale : f32
      %r = math.roundeven %s : f32
      %l = arith.maximumf %r, %lo : f32
      %h = arith.minimumf %l, %hi : f32
      %z = arith.fptosi %h : f32 to i8
      linalg.yield %z : i8
    } -> tensor<16x16xi8>
    func.return %q : tensor<16x16xi8>""",
    )
    result = discover(design, source)
    assert [r["exit"] for r in result["regions"]] == ["raw", "scaled"]
    assert result["partitions"] == [[], [0], [1]]
    explicit_rounding = source.replace(
        "arith.sitofp %v : i32 to f32",
        '"arith.sitofp"(%v) {roundingmode = "downward"} : (i32) -> f32',
    )
    assert [r["exit"] for r in discover(design, explicit_rounding)["regions"]] == ["raw"]
    batched = (source.replace("tensor<", "tensor<2x").replace("(m, n, k) -> (", "(b,m,n,k) -> (b,")
               .replace('["parallel", "parallel", "reduction"]', '["parallel", "parallel", "parallel", "reduction"]')
               .replace("(i,j)->(i,j)", "(b,i,j)->(b,i,j)").replace('["parallel","parallel"]', '["parallel","parallel","parallel"]'))
    assert discover(design, batched)["regions"][-1]["parameters"] == {"batch": 2, "scale": 0.5}
    changed = source.replace("math.roundeven", "math.floor")
    remaining = discover(design, changed)
    assert [r["exit"] for r in remaining["regions"]] == ["raw"]
    residual = placement_space(changed, remaining)
    (floor,) = [op for op in residual["operations"] if "math.floor" in op["body_ops"]]
    assert floor["placement"] == "host_under_current_rules" and not floor["regions"]


def test_layer_comparison_and_perplexity():
    import numpy as np

    from merlin.verification.design_quality import _metrics, compare_layer

    ref = np.array([1], dtype=np.float32)
    value = np.nextafter(ref, 2 * ref)
    assert not compare_layer(value, ref, {}, "x")
    assert compare_layer(value, ref, {"layers": {"x": {"atol": 1e-4}}}, "x")
    assert not compare_layer(ref.astype(np.int32), ref, {}, "x")
    policy = {
        "kind": "next_token_distribution",
        "reporting": {"perplexity": {"threshold": "report_only"}},
    }
    values = [
        np.array([[0.0, 0.0]]),
        np.array([[0.0, 0.0]]),
        np.array([[-300.0, 300.0]]),
    ]
    metrics = _metrics(policy, values, values, np.array([0, 1]))
    assert metrics["perplexity"] == 2
    assert metrics["kl_mean"] == 0


def test_signed_shift_ties(design):
    for v, even, up in [(-3, -2, -1), (-1, 0, 0), (1, 0, 1), (3, 2, 2)]:
        assert evaluate(design, "shift_rne", v, shift=1) == even
        assert evaluate(design, "requant_half_up", v, shift=1) == up


def test_shared_rhs_partitions(design):
    text = generate_matmul(design, "partial_tiles")["program"]
    start = text.index("    %result = ")
    end = text.index("    func.return")
    op = text[start:end]
    source = (
        text[:end]
        + op.replace("%result", "%sibling").replace("ins(%lhs,", "ins(%other,")
        + text[end:]
    )
    source = source.replace("@forward(", "@forward(%other: tensor<17x33xi8>, ")
    source = source.replace(
        "-> tensor<17x19xi32> {\n", "-> (tensor<17x19xi32>, tensor<17x19xi32>) {\n", 1
    )
    source = source.replace(
        "return %result : tensor<17x19xi32>",
        "return %result, %sibling : tensor<17x19xi32>, tensor<17x19xi32>",
    )
    report = discover(design, source)
    assert report["regions"][-1]["parameters"] == {"retain": "rhs"}
    three = (
        source.replace("    func.return", op.replace("%result", "%third") + "    func.return", 1)
        .replace("-> (tensor<17x19xi32>, tensor<17x19xi32>)", "-> (tensor<17x19xi32>, tensor<17x19xi32>, tensor<17x19xi32>)")
        .replace("return %result, %sibling : tensor<17x19xi32>, tensor<17x19xi32>",
                 "return %result, %sibling, %third : tensor<17x19xi32>, tensor<17x19xi32>, tensor<17x19xi32>")
    )
    limited = discover(design, three, limit=1)
    assert not limited["complete_for_rules"]
    retained = [row for row in limited["regions"] if row["parameters"].get("retain") == "rhs"]
    assert sorted(len(row["ops"]) for row in retained) == [2, 2, 3]
    full = discover(design, three)
    assert any(len(partition) == 1 and len(full["regions"][partition[0]]["ops"]) == 3
               for partition in full["partitions"])
    assert [group["parameters"] for group in report["grouped_products"]] == [{"row_stack": "rhs"}, {"batch_products": 2}]
    space = placement_space(source, report)
    assert space["illustrative_partition"] == [2]
    assert len(space["region_boundaries"][2]["outputs"]) == 2
    assert {f"arg:{i}" for i in range(3)} <= set(space["region_boundaries"][2]["inputs"])
    assert sum(op["placement"] == "device_candidate" for op in space["operations"]) == 2
    assert sorted(report["partitions"]) == sorted([[], [0], [1], [0, 1], [2]])
    computed = (source.replace("    %result =", "    %weight = tensor.cast %rhs : tensor<33x19xi8> to tensor<33x19xi8>\n    %result =", 1)
                .replace("ins(%lhs, %rhs", "ins(%lhs, %weight").replace("ins(%other, %rhs", "ins(%other, %weight"))
    assert discover(design, computed, regions_only=True)["regions"][-1]["parameters"] == {"retain": "rhs"}


def test_model_dataset_is_a_portable_content_pin(design):
    from merlin.contracts.applications import Dataset

    for workload in design.application["workloads"]:
        if "dataset" in workload:
            Dataset(**workload["dataset"])
    with raises(ValueError, contains="SHA-256"):
        Dataset(manifest_sha256="missing")


def test_pinned_quality_cohort(design, tmp_path):
    import hashlib

    import numpy as np

    from merlin.verification.design_quality import score

    def pin(path):
        return {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    outputs = tmp_path / "scores.npz"
    inputs = tmp_path / "input.npz"
    np.savez(outputs, out0=np.eye(1, 8, dtype=np.float32))
    np.savez(inputs, image=np.ones((2, 2)))
    dataset = tmp_path / "evaluation.json"
    dataset.write_text(
        json.dumps(
            {
                "models": {
                    "resnet50": {
                        "selection": [{"id": "v00", "split": "visible"}],
                        "derived": {"visible/v00/inputs.npz": pin(inputs)["sha256"]},
                    }
                }
            }
        )
    )
    app = deepcopy(design)
    app.application["workloads"][0]["dataset"]["manifest_sha256"] = pin(dataset)[
        "sha256"
    ]
    invocation = {k: pin(outputs) for k in ("baseline", "fp32", "deployed", "actual")}
    invocation["phase"] = "model"
    capture = tmp_path / "bundle.json"
    capture.write_text(
        json.dumps(
            {
                "schema": "m2m.bundle",
                "workload": {"name": "resnet50_v1_5"},
                "programs": [
                    {
                        "name": "forward",
                        "results": [{"key": "out0", "shape": [1, 8], "dtype": "f32"}],
                    }
                ],
            }
        )
    )
    selection = {
        "capture_manifest": pin(capture),
        "design_sha256": app.sha256,
        "workload": "resnet50",
        "split": "visible",
        "evaluation_manifest": pin(dataset),
        "samples": {
            "v00": {
                "input": "v00",
                "input_file": pin(inputs),
                "invocations": [invocation],
            }
        },
    }
    manifest = tmp_path / "selection.json"
    manifest.write_text(json.dumps(selection))
    assert score(app, "resnet50", manifest)["ok"]
    other = dict(selection["evaluation_manifest"], sha256="0" * 64)
    manifest.write_text(json.dumps(dict(selection, evaluation_manifest=other)))
    with raises(ValueError, contains="evaluation roster"):
        score(app, "resnet50", manifest)
    extra = json.loads(capture.read_text())
    extra["programs"][0]["results"].append({"key": "out1", "shape": [8], "dtype": "i32"})
    incomplete = tmp_path / "two-results.json"
    incomplete.write_text(json.dumps(extra))
    manifest.write_text(json.dumps(dict(selection, capture_manifest=pin(incomplete))))
    with raises(ValueError, contains="all deployed output arrays"):
        score(app, "resnet50", manifest)
    changed = tmp_path / "changed.npz"
    np.savez(changed, out0=np.zeros((1, 8), np.float32) + 0.25)
    invocation["actual"] = pin(changed)
    manifest.write_text(json.dumps(selection))
    assert not score(app, "resnet50", manifest)["ok"]
    selection["samples"].clear()
    manifest.write_text(json.dumps(selection))
    with raises(ValueError, contains="incomplete"):
        score(app, "resnet50", manifest)


def test_continuation_comes_from_frozen_corpus(tmp_path):
    import hashlib
    import numpy as np
    from merlin.verification.design_quality import _continuation

    def tokens(name, values):
        path = tmp_path / name
        np.savez(path, tokens=np.asarray(values))
        return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    row = {
        "input_file": tokens("input.npz", [9, 3, 4, 2, 8]),
        "prefill_input": tokens("prefix.npz", [[9, 3]]),
    }
    np.testing.assert_array_equal(_continuation(tmp_path, row, 2), [4, 2])
    row["continuation"] = tokens("wrong.npz", [2, 8])
    with raises(ValueError, contains="continuation differs"):
        _continuation(tmp_path, row, 2)


def test_product_order_and_repeated_operand(design):
    source = generate_matmul(design, "partial_tiles")["program"]
    operands = "arith.muli %wide_a, %wide_b"
    assert source.count(operands) == 1
    swapped = source.replace(operands, "arith.muli %wide_b, %wide_a")
    square = source.replace(operands, "arith.muli %wide_a, %wide_a")
    assert discover(design, swapped)["regions"] == discover(design, source)["regions"]
    assert not discover(design, square)["regions"]
