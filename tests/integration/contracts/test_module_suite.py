"""Distinguish refused modules, checked host programs and dispatch witnesses."""

import json
from collections import Counter
from copy import deepcopy

import pytest

from merlin.cli import main
from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.oot.repository.scaffold import create
from merlin.testgen.modules.suite import run_modules


def test_capture_refusal_does_not_erase_a_placement(tmp_path, monkeypatch, capsys):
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
    assert "no module placed byte_sum, byte_pool" in capsys.readouterr().err
    report = json.loads((out / "report.json").read_text())
    assert report["complete"] and report["device_execution"] == "unmeasured"
    assert report["summary"]["module_refusals"] == 1
    assert report["modules"]["image_stem"]["stage"] == "capture"
    assert report["modules"]["matmul_edges"]["checked_with_dispatch"] == 1
    assert main([*args, "--module", "image_stem"]) == 2  # Refuse to overwrite.
    assert json.loads((out / "report.json").read_text()) == report


def test_a_residual_of_images_reaches_the_byte_sum(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    report = run_modules(load_design(repo_root() / "examples/designs/gemmini/spec"), tmp_path / "suite",
                         names=["quantized_residual"])
    assert report["operations"]["byte_sum"]["status"] == "placed"


def test_a_compiler_that_takes_whole_readouts_keeps_its_modules(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    spec, compiler = repo_root() / "examples/designs/gemmini/spec", tmp_path / "compiler"
    create(compiler, target="gemmini", flavor="xdsl", levels=["isa"], design=spec, input="merlin.placed",
           outlined_dispatches=True, author_lowering=True)
    report = run_modules(load_design(spec), tmp_path / "suite", names=["relu_feed_forward"], compiler=compiler)
    assert report["modules"]["relu_feed_forward"]["checked_placements"] == {"accumulate": 2, "matmul": 2}
    assert report["operations"]["accumulate"]["status"] == "placed"


@pytest.mark.parametrize(("name", "mappings"), [
    ("atlas", {"mxu0_matmul", "bias", "scale", "tanh"}), ("mx_gemmini", {"projection", "add", "multiply", "vpu_scalar"})])
def test_a_module_reaches_the_matmul_and_the_vector_unit(tmp_path, name, mappings):
    """The suite computes each placed operation again as the device does it, and finds the errors within the limits."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    spec, out = repo_root() / "examples/designs" / name / "spec", tmp_path / "suite"
    assert main(["design", "module-tests", str(spec), "--module", "gelu_layer", "--seed", "11",
                 "--out", str(out), "--tolerance", "0.0625", "--require-dispatch"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert {mapping for mapping, row in report["operations"].items() if row["status"] == "placed"} == mappings
    program, = json.loads((out / "gelu_layer/qualification/programs.json").read_text()).values()
    computed = program["device_arithmetic"]
    assert Counter(row["mapping"] for row in computed) == report["modules"]["gelu_layer"]["checked_placements"]
    product, = [row for row in computed if row["mapping"] in report["available_profiles"]]
    assert 0 < product["tile_rel_l2"] <= product["maximum"]


def test_layers_and_padded_convolutions_reach_the_matmul(tmp_path):
    """Two layers in a row, and patches of a padded signal that a matmul of several tiles reads."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    report = run_modules(load_design(repo_root() / "examples/designs/mx_gemmini/spec"), tmp_path / "suite",
                         names=["relu_feed_forward", "temporal_conv"], tolerance=0.0625)
    assert {name: row["checked_placements"] for name, row in report["modules"].items()} == {
        "relu_feed_forward": {"projection": 2, "add": 2, "maximum": 1}, "temporal_conv": {"projection": 1, "maximum": 1}}


def test_each_matmul_mapping_runs_on_numbers_that_it_admits(tmp_path):
    """Placement prefers one of the two matmul units of Atlas. The other one takes no subnormal FP8 numbers."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    report = run_modules(load_design(repo_root() / "examples/designs/atlas/spec"), tmp_path / "suite",
                         names=["matmul_edges"], tolerance=0.0625)
    assert {name: report["operations"][name]["status"] for name in ("mxu0_matmul", "mxu1_matmul")} == {
        "mxu0_matmul": "placed", "mxu1_matmul": "placed"}


def test_a_device_error_above_the_limit_fails_the_program(tmp_path):
    """The matmul of MX-Gemmini rounds more than PyTorch does. Without a limit it has to be exact."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.capture")
    design = deepcopy(load_design(repo_root() / "examples/designs/mx_gemmini/spec"))
    design.application["acceptance"]["device_errors"]["maximum"] = {}
    report = run_modules(design, tmp_path / "suite", names=["matmul_edges"], tolerance=0.0625)
    failure = report["modules"]["matmul_edges"]["failures"]["matmul_edges"]
    assert failure.startswith("above the error limit of the design: projection")
    assert report["operations"]["projection"]["status"] != "placed"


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
