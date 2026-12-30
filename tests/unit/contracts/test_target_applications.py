"""Match the same external capture phases regardless of a design's local names."""

from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.applications import Capture, require_model_quality, workloads
from merlin.contracts.structure import component_specs


@pytest.mark.parametrize("spec", component_specs(Path("examples/designs")), ids=lambda spec: spec.parent.name)
def test_target_applications(spec):
    design = load_design(spec)
    captures = {row["id"]: row for row in design.application["workloads"] if "capture" in row}
    expected = {
        "resnet50": ("resnet50_v1_5", ("forward",)),
        "tiny_llama": ("tiny_llama", ("prefill", "decode")),
        "smolvla": ("smolvla", ("prefix_encode", "flow_denoise", "action_decode")),
    }
    for model, (capture, phases) in expected.items():
        row = captures[model]
        assert row["capture"] == capture
        aliases = row.get("capture_phases", {})
        assert tuple(aliases.get(p, p) for p in row["phases"]) == phases
        if design.name == "gemmini":
            require_model_quality(row)
        else:
            with pytest.raises(ValueError, match="evaluation roster"):
                require_model_quality(row)


def test_capture_presets_are_independent_and_require_a_policy():
    first = Capture.standard()
    first[0]["phases"].clear()
    assert Capture.standard()[0]["phases"] == ["forward"]
    with pytest.raises(ValueError, match="acceptance"):
        workloads("test", probes=Capture.standard(), unresolved=())
    assert Capture.unqualified("test", "Untested.")["acceptance"]["kind"] == "unresolved"
    with pytest.raises(ValueError, match="nonempty"):
        Capture.unqualified("test", "")
    assert workloads("test", unresolved=())["acceptance"] == {}


@pytest.mark.parametrize("criteria", [
    None, {}, "exact_integer", {"knd": "exact_integer", "scope": "x"},
    {"kind": "exact_integer", "scope": " "}, {"kind": "approx", "scope": "x"},
])
def test_malformed_acceptance_fails_before_generation(criteria):
    design = load_design("examples/designs/gemmini/spec")
    design.application["acceptance"] = criteria
    with pytest.raises(ValueError, match="acceptance"):
        design.validate()
