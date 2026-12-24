"""Block scales: what the application chooses, and what the hardware fixes."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.block_scales import device_conversions, headroom, largest_element, scale_report, scale_rule

MX = load_design(Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini/spec")
REQUANTIZER = {"mode": "floor", "max_exp": 0, "smallest_peak": 2.0**-23}


def choose(default, alternatives=(), **scales):
    """MX-Gemmini with another choice. Building the record validates it."""
    return replace(MX, application={**MX.application, "formats": {
        "default": default, "alternatives": alternatives, "scales": scales}})


def test_torchao_is_the_default_and_each_operand_can_have_its_own_rule():
    torchao = {"mode": "rceil", "max_pos": 6.0, "smallest_peak": 2.0**-126}
    assert [scale_rule(MX, name, "weights") for name in ("mxfp4", "mxfp8", "bf16")] == [torchao, REQUANTIZER, None]
    design = choose("mxfp4", mxfp4={"activations": "requantizer"}, mxfp8={"mode": "floor"})
    assert [scale_rule(design, "mxfp4", operand) for operand in ("activations", "weights")] == [REQUANTIZER, torchao]
    assert scale_rule(design, "mxfp8", "weights")["max_exp"] == 8


def test_the_device_converts_only_by_its_own_rule():
    assert device_conversions(MX, "mxfp4", REQUANTIZER) == [
        "loop_matmul_local", "store_quantized", "requantize", "requantize_resident"]
    assert device_conversions(MX, "mxfp4", scale_rule(MX, "mxfp4", "activations")) == []
    assert device_conversions(MX, "mxfp6", REQUANTIZER) == []      # the requantizer writes FP6 only as codebook indices


@pytest.mark.parametrize("rule, largest", (
    ({"mode": "rceil", "max_pos": 6.0}, 6), ({"mode": "floor", "max_exp": 2}, 6), ({"mode": "floor", "max_exp": 0}, 2),
    ({"mode": "ceil", "max_exp": 1}, 2), ({"mode": "even", "max_exp": 1}, 3)))
def test_the_largest_element_follows_from_the_rule(rule, largest):
    assert largest_element(MX, "mxfp4", rule) == largest


def test_headroom_counts_the_products_that_fit():
    # 36 seven times is 240 after rounding. The eighth would need 276, and the sum ends at 248.
    assert headroom(choose("mxfp4"), "mxfp4") == {"mesh": (7, 16)}
    assert headroom(choose("mxfp4", mxfp4={"activations": "requantizer"}), "mxfp4") == {"mesh": (16, 16)}
    assert headroom(MX, "mxfp8") == {"mesh": (16, 16)}
    report = scale_report(choose("mxfp8", [("mxfp4", ["*.mlp.*"])], mxfp8="requantizer"))
    assert {name: row["headroom"] for name, row in report.items()} == {"mxfp8": {"mesh": "16 of 16"}, "mxfp4": {"mesh": "7 of 16"}}


@pytest.mark.parametrize("default, scales, message", (
    ("mxfp8", {}, 'up to 448 and 448.* end at 248.*"requantizer"'),
    ("mxfp8", {"bf16": "requantizer"}, "bf16 is no block-scaled format"),
    ("mxfp4", {"mxfp4": "converter"}, "no scale rule converter; it has requantizer"),
    ("mxfp4", {"mxfp4": {"mode": "round"}}, "one of floor, ceil, even, rceil"),
    ("mxfp4", {"mxfp4": {"weights": {"mode": "rceil", "max_exp": 1}}}, "takes max_pos, not max_exp"),
))
def test_a_rule_the_hardware_has_no_room_for_or_nobody_knows_is_refused(default, scales, message):
    with pytest.raises(ValueError, match=message):
        choose(default, **scales)
