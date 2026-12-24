"""The formats an application chooses for its matrix products, against what the hardware multiplies."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.format_choice import format_of, multiplied_formats, scale_rule

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
MX = load_design(DESIGNS / "mx_gemmini/spec")


def choose(**formats):
    return replace(MX, application={**MX.application, "formats": formats})


def test_the_isa_says_which_formats_can_be_chosen():
    assert {name: multiplied_formats(load_design(DESIGNS / name / "spec")) for name in ("atlas", "gemmini", "mx_gemmini")} == {
        "atlas": ["fp8"], "gemmini": ["int8"], "mx_gemmini": ["mxfp8", "mxfp6", "mxfp4", "mxfp6_lut"]}


def test_a_layer_gets_the_first_matching_alternative_or_the_default():
    design = choose(default="mxfp8", alternatives={"mxfp4": ["*.mlp.*"], "mxfp6": ["layers.0.*"]})
    assert [format_of(design, layer) for layer in ("layers.0.mlp.up", "layers.0.attn.q", "layers.1.attn.q")] == [
        "mxfp4", "mxfp6", "mxfp8"]


def test_software_scales_follow_torchao_unless_the_application_says_otherwise():
    torchao = {"mode": "rceil", "max_pos": 6.0, "smallest_peak": 2.0**-126}
    hardware = {"mode": "floor", "max_exp": 0, "smallest_peak": 2.0**-23}
    assert [scale_rule(MX, name) for name in ("mxfp4", "mxfp8", "bf16")] == [torchao, hardware, None]
    design = choose(default="mxfp4", scales={"mxfp4": {"mode": "floor"}, "mxfp8": {"mode": "rceil", "max_pos": 2.0}})
    assert scale_rule(design, "mxfp4") == {"mode": "floor", "max_exp": 2, "smallest_peak": 2.0**-126}
    assert scale_rule(design, "mxfp8")["max_pos"] == 2.0


@pytest.mark.parametrize("formats, message", (
    ({"default": "int8"}, "does not multiply int8; it has mxfp8, mxfp6, mxfp4, mxfp6_lut"),
    ({"default": "mxfp8", "alternatives": {"mxfp4": []}}, "needs the patterns"),
    ({"alternatives": {"mxfp4": ["*"]}}, "needs a default"),
    ({"default": "mxfp8", "scales": {"bf16": "hardware"}}, "bf16 is no block-scaled format"),
    ({"default": "mxfp8", "scales": {"mxfp4": {"mode": "round"}}}, "one of floor, ceil, even, rceil"),
    ({"default": "mxfp8", "scales": {"mxfp4": {"mode": "rceil", "max_exp": 1}}}, "takes max_pos, not max_exp"),
))
def test_an_impossible_choice_is_refused(formats, message):
    with pytest.raises(ValueError, match=message):
        choose(**formats)
