"""Distinguish refused modules, checked host programs and dispatch witnesses."""

import json

import pytest

from merlin.cli import main
from merlin.common.paths import repo_root


def test_capture_refusal_does_not_erase_a_placement(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    capture = pytest.importorskip("m2m.capture")
    original = capture.capture

    def refuse_one(workload, **kwargs):
        if workload.parent.name == "image_stem":
            raise ValueError("test refusal")
        return original(workload, **kwargs)

    monkeypatch.setattr(capture, "capture", refuse_one)
    spec = repo_root() / "examples/designs/gemmini/spec"
    out = tmp_path / "suite"
    args = ["design", "module-tests", str(spec), "--seed", "11", "--out", str(out)]
    assert main([*args, "--module", "image_stem", "--module", "matmul_edges"]) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["complete"] and report["device_execution"] == "unmeasured"
    assert report["summary"]["module_refusals"] == 1
    assert report["modules"]["image_stem"]["stage"] == "capture"
    assert report["modules"]["matmul_edges"]["checked_with_dispatch"] == 1
    assert main([*args, "--module", "image_stem"]) == 2  # Refuse to overwrite.
    assert json.loads((out / "report.json").read_text()) == report


@pytest.mark.parametrize(("name", "size", "matmul", "vector"), [
    ("atlas", "32x32", "mxu0_matmul", {"relu", "scale"}), ("mx_gemmini", "32x8", "projection", {"maximum", "multiply"})])
def test_a_pytorch_module_reaches_the_matmul_and_the_vector_unit(tmp_path, name, size, matmul, vector):
    """The second run has the size of a tile of the vector unit, so all of the module is on the device."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    spec, out = repo_root() / "examples/designs" / name / "spec", tmp_path / "suite"
    assert main(["design", "module-tests", str(spec), "--module", "half_step_feed_forward", "--seed", "11",
                 "--out", str(out), "--tolerance", "0.0625", "--require-dispatch"]) == 0
    report = json.loads((out / "report.json").read_text())
    run = f"half_step_feed_forward_{size}"
    assert report["modules"][run]["checked_placements"] == {matmul: 2, **dict.fromkeys(vector, 1)}
    assert all(run in report["operations"][mapping]["placed_in"] for mapping in (matmul, *vector))
    program, = json.loads((out / run / "qualification/programs.json").read_text()).values()
    products = [row for row in program["device_arithmetic"]["dispatches"] if row["mapping"] == matmul]
    assert len(products) == 2 and all(0 < row["error"] <= row["maximum"] for row in products)


def test_checked_host_output_does_not_satisfy_require_dispatch(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    spec = repo_root() / "examples/designs/atlas/spec"
    out = tmp_path / "host"
    args = ["design", "module-tests", str(spec), "--module", "max_pool", "--seed", "11",
            "--out", str(out), "--tolerance", "0.0625", "--require-dispatch"]
    assert main(args) == 1
    summary = json.loads((out / "report.json").read_text())["summary"]
    assert summary["checked"] == 1 and summary["checked_with_dispatch"] == 0
