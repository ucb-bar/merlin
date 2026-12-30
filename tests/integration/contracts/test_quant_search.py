"""Check actual TorchAO capture, including a phase that has no quantizable product."""

import json
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design
from merlin.testgen.support.dispatch import report_bundles
from merlin.testgen.quantization.search import compare_profiles
from merlin.testgen.workload import write_workload


@pytest.mark.parametrize("float_only", (False, True))
def test_design_observer_profiles(tmp_path, monkeypatch, float_only):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao")
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    )
    workload = tmp_path / "workload"
    write_workload(design, "partial_tiles", workload, linear=True)
    if float_only:
        (workload / "model.py").write_text("""
import torch
from m2m.workload import Program

def build(params, *, seed):
    x = torch.tensor([[-1., 2.]])
    return [Program("forward", torch.nn.ReLU(), (x,), calibration=lambda: iter([(x,)]))]
""")
    out = tmp_path / "comparison"
    report = compare_profiles(design, str(workload), "matmul", 2, [], None, 8, out)
    assert len({v["recipe_sha256"] for v in report["variants"]}) == 2
    for variant in report["variants"]:
        (phase,) = variant["programs"]
        assert variant["oot_refusals"] is None
        assert variant["host_verification_ok"] and phase["captured_outputs_exact"]
        assert phase["quantization"]["integerized"] == int(not float_only)
        space = json.loads((out / variant["observer"] / "dispatch.json").read_text())
        (program,) = space["programs"]
        assert len(program["candidates"]["regions"]) == int(not float_only)
        assert not space["execution_receipts"]
        if not float_only:
            (rid,) = program["illustrative_partition"]
            assert program["candidates"]["regions"][rid]["exit"] == "raw"
            (relu,) = [
                s
                for s in program["deployed_sites"]
                if s["overload"] == "aten.relu.default"
            ]
            assert any(
                program["operations"][i]["placement"] == "host_under_current_rules"
                for i in relu["operations"]
            )

    if not float_only:
        bad = tmp_path / "receipt.json"
        bad.write_text(
            json.dumps(
                {
                    "schema": "merlin.device_witness",
                    "design_sha256": design.sha256,
                    "bundle_sha256": program["bundle_sha256"],
                    "comparison": "exact",
                    "outputs_checked": 1,
                    "instructions": ["MVOUT"],
                    "program": program["program"],
                    "prepared_sha256": "0" * 64,
                    "region": program["candidates"]["regions"][0],
                }
            )
        )
        with raises(ValueError, contains="prepared program or region"):
            report_bundles(design, [out / variant["observer"] / "bundle"], [bad])


def test_w4a4_survives_between_two_quantized_layers(tmp_path, monkeypatch):
    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao")
    from merlin.api import prepare
    from merlin.compiler.frontend import ir
    from merlin.verification.numerical import read_safetensors

    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    )
    workload = tmp_path / "chain"
    write_workload(design, "partial_tiles", workload, linear=True)
    model = workload / "model.py"
    model.write_text(
        model.read_text().replace(
            "torch.nn.ReLU()", "torch.nn.ReLU(), torch.nn.Linear(n, m)"
        )
    )
    out = tmp_path / "w4a4"
    report = compare_profiles(
        design, str(workload), "matmul", 2, [], None, 16, out, quant_format="W4A4"
    )
    for v in report["variants"]:
        bundle = out / v["directory"] / "bundle"
        (program,) = prepare(bundle)
        clamps = [
            tuple(op.properties[key].value.data for key in ("quant_min", "quant_max"))
            for op in ir.parse(program.received_text).walk()
            if ir.op_name(op) == "quant_ext.quantize_per_tensor"
        ]
        assert clamps == [(-8, 7), (-8, 7)]
        record = program.program.record
        frozen = read_safetensors(bundle / record["dir"] / "weights.safetensors")
        weights = [v for v in frozen.values() if v.dtype.name == "int8"]
        assert len(weights) == 2 and all(
            w.min() >= -7 and w.max() <= 7 for w in weights
        )
        assert v["programs"][0]["candidate_regions"] == 2 and v["host_verification_ok"]


def test_application_capture_and_operator_search_use_the_same_grid(tmp_path, monkeypatch):
    import sys
    from dataclasses import replace
    from merlin.common import cache
    from merlin.compiler.quantization.workload import capture_workload

    pytest.importorskip("m2m.api")
    pytest.importorskip("torchao")
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "default")
    monkeypatch.setenv(cache.ROOT_ENV, str(tmp_path / "cache"))
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = tmp_path / "linear"
    write_workload(design, "partial_tiles", source, linear=True)
    workload = {"id": "test_linear", "capture": str(source), "phases": ["forward"]}
    design = replace(design, application={**design.application, "workloads": [workload]})
    run = capture_workload(design, "test_linear", "matmul", sys.executable, [], tmp_path / "capture",
                           quant_format="W4A4", observer="minmax", calibration_count=2)
    search = tmp_path / "search"
    compare_profiles(design, "test_linear", "matmul", 2, [], None, 256, search, quant_format="W4A4")
    variant = search / "W4A4/minmax"
    selected = json.loads((run / "recipe.json").read_text())
    assert selected == json.loads((variant / "bundle/recipe.json").read_text())
    assert selected["epilogue"]["exits"] == {"accumulator": True, "requant": False}
    phase = json.loads((variant / "dispatch.json").read_text())["programs"][0]
    placement = json.loads((run / "forward/placement.json").read_text())
    assert placement["candidates"] == phase["candidates"]
    assert placement["operations"] == phase["operations"]
