"""The formats an application chooses for its matrix products, against what the hardware multiplies."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.format_choice import format_of, multiplied_formats

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
MX = load_design(DESIGNS / "mx_gemmini/spec")


def choose(**formats):
    scales = MX.application["formats"]["scales"]
    return replace(MX, application={**MX.application, "formats": {"scales": scales, **formats}})


def test_the_isa_says_which_formats_can_be_chosen():
    assert {name: multiplied_formats(load_design(DESIGNS / name / "spec")) for name in ("atlas", "gemmini", "mx_gemmini")} == {
        "atlas": ["fp8"], "gemmini": ["int8"], "mx_gemmini": ["mxfp8", "mxfp6", "mxfp4", "mxfp6_lut"]}


def test_a_layer_gets_the_first_matching_alternative_or_the_default():
    alternatives = [("mxfp4", ["*.mlp.*"]), ("mxfp6", ["layers.0.*"])]
    design = choose(default="mxfp8", alternatives=alternatives)
    assert [format_of(design, layer) for layer in ("layers.0.mlp.up", "layers.0.attn.q", "layers.1.attn.q")] == [
        "mxfp4", "mxfp6", "mxfp8"]
    # The order decides, so it is part of the design.
    assert design.sha256 != choose(default="mxfp8", alternatives=alternatives[::-1]).sha256


@pytest.mark.parametrize("formats, message", (
    ({"default": "int8"}, "does not multiply int8; it has mxfp8, mxfp6, mxfp4, mxfp6_lut"),
    ({"default": "mxfp8", "alternatives": [("mxfp4", [])]}, "with the patterns"),
    ({"alternatives": [("mxfp4", ["*"])]}, "needs a default"),
))
def test_an_impossible_choice_is_refused(formats, message):
    with pytest.raises(ValueError, match=message):
        choose(**formats)
