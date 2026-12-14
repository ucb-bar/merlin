"""Architecture traits derived from the shared design descriptions."""

from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design
from merlin.contracts.traits import TRAITS, derive

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"


@pytest.mark.parametrize("name, expected, unknown", [
    ("gemmini", {"systolic", "weight_stationary", "scratchpad", "accumulator", "banked", "explicit_dma", "rocc",
                 "queued_dependency", "hardware_hazards", "int8_int32acc"}, set()),
    ("atlas", {"systolic", "weight_stationary", "scratchpad", "banked", "explicit_dma", "mmio_csr", "in_order",
               "software_hazards", "fp8", "bf16"}, set()),
    ("mx_gemmini", {"systolic", "weight_stationary", "scratchpad", "accumulator", "banked", "explicit_dma", "rocc",
                    "queued_dependency", "hardware_hazards", "fp8", "bf16", "block_scaled"}, set()),
])
def test_traits_follow_the_declarations(name, expected, unknown):
    traits = derive(load_design(DESIGNS / name / "spec"))
    assert traits.present == expected
    assert set(traits.unknown) == unknown
    assert set(traits.evidence) == expected


def test_requirements_outside_the_vocabulary_are_errors():
    traits = derive(load_design(DESIGNS / "gemmini" / "spec"))
    assert traits.satisfies({"systolic", "accumulator"}) and not traits.satisfies({"simt"})
    assert traits.present <= TRAITS
    with raises(ValueError, contains="unknown trait"):
        traits.satisfies({"gemmini"})
