"""Check actual TorchAO capture, including a phase that has no quantizable product."""

import json
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen.dispatch import report_bundles
from merlin.testgen.quant_search import compare_profiles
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
        with pytest.raises(ValueError, match="prepared program or region"):
            report_bundles(design, [out / variant["observer"] / "bundle"], [bad])
