"""Match the same external capture phases regardless of a design's local names."""

from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.applications import require_model_quality


@pytest.mark.parametrize("name", ["gemmini", "atlas", "mx_gemmini"])
def test_target_applications(name):
    designs = Path(__file__).resolve().parents[3] / "examples/designs"
    design = load_design(designs / name / "spec")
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
        if name == "gemmini":
            require_model_quality(row)
        else:
            with pytest.raises(ValueError, match="evaluation roster"):
                require_model_quality(row)
