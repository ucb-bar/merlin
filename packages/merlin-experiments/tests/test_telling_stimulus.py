"""The writer draws a stimulus whose expected results show the operands, the element places and the clamp."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from merlin_experiments.phase0.telling_stimulus import not_shown, widen
from merlin_experiments.phase0.writer import _write_capsule

from merlin.targetgen import capsule_golden
from merlin.targetgen import corpus_spec as CS
from merlin.targetgen.golden_store import load_golden

_MATMUL = {"op": "matmul", "M": 4, "K": 4, "N": 4, "epilogue": ["acc_scale"], "output_dtype": "i8"}


def _written(tmp_path, **fields) -> tuple[dict, dict]:
    binding = CS.CorpusBinding(
        target="synthetic", tile_dim=4, operand_dtype="int8", accum_dtype="int32", integer=True, tiers=["L0"],
        compare="exact_int", classes_for=lambda **_: [],
    )  # fmt: skip
    entry = {"name": "T_stimulus", "cat": "layers", "kind": "layer", "source_role": "derived_sweep",
             "source_reference": "test", "stimulus_range": [-4, 3], **fields}  # fmt: skip
    directory = _write_capsule(entry, binding, tmp_path)
    capsule = yaml.safe_load((directory / "capsule.yaml").read_text())
    return capsule, {name: np.asarray(values) for name, values in load_golden(directory)["outputs"].items()}


def _hidden(capsule: dict, *, may_clamp: bool) -> set[str]:
    return not_shown({**capsule, "__dir__": ""}, capsule_golden.golden, may_clamp=may_clamp)


@pytest.mark.parametrize("scale", [2.0**-4, 2.0**-7])
def test_a_scaled_readout_clamps_some_elements_and_not_all(tmp_path, scale):
    capsule, outputs = _written(tmp_path, **_MATMUL, acc_scale=scale)
    (values,) = outputs.values()
    clamped = np.isin(values, (-128, 127))
    assert clamped.any() and not clamped.all()


def test_a_result_that_is_the_same_everywhere_gets_a_wider_stimulus(tmp_path):
    # A gain of 2**-13 rounds every sum of the declared range to zero, and no sum of the widest one reaches the clamp.
    capsule, outputs = _written(tmp_path, **_MATMUL, acc_scale=2.0**-13)
    assert capsule["stimulus_range"] == [-128, 127]
    assert len(np.unique(next(iter(outputs.values())))) > 2


def test_one_element_cannot_show_the_scale_and_the_clamp(tmp_path):
    capsule, outputs = _written(tmp_path, **{**_MATMUL, "M": 1, "K": 64, "N": 1}, acc_scale=0.25)
    assert capsule["stimulus_range"] == [-4, 3] and _hidden(capsule, may_clamp=True) == {"clamp"}
    assert not np.isin(next(iter(outputs.values())), (-128, 127)).any()


def test_a_stimulus_that_shows_everything_is_kept(tmp_path):
    capsule, _ = _written(tmp_path, op="matmul", M=4, K=4, N=4, epilogue=[])
    assert capsule["stimulus_range"] == [-4, 3] and not _hidden(capsule, may_clamp=False)


def test_a_capsule_does_not_say_what_it_cannot_show(tmp_path):
    capsule, outputs = _written(tmp_path, op="fill", shape=[4, 4], value_code=3)
    assert capsule["stimulus_range"] == [-4, 3]
    assert _hidden(capsule, may_clamp=False) >= set(outputs)
    assert "not_shown" not in capsule


def test_the_range_stops_where_a_sum_is_no_longer_exact():
    capsule = {
        "operation": {"op": "matmul", "attributes": {"lhs": "A", "weight": "W", "out": "Y", "output_dtype": "i32"}},
        "inputs": [
            {"name": name, "shape": [2, 2], "dtype": "i8", "role": role}
            for name, role in zip("AW", ("input", "weight"), strict=True)
        ],
        "input_palette": {
            "schema": "merlin.component_input_palette.v1",
            "inputs": [{"name": "W", "axis": "linear", "values": [0], "offset": 0}],
        },
        "stimulus_range": [-4, 4],
    }
    tried = []

    def require_exact(candidate):
        tried.append(candidate["stimulus_range"])
        if candidate["stimulus_range"][1] > 16:
            raise ValueError("too wide")

    kept = widen(capsule, capsule_golden.golden, require_exact)
    assert tried == [[-4, 4], [-8, 8], [-16, 16], [-32, 32]]
    assert kept == capsule
    assert not_shown(capsule, capsule_golden.golden, may_clamp=False) == {"A", "W", "Y"}
