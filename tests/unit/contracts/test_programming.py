"""Every design's software target answers the same questions from its own instructions and storage."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_target
from merlin.contracts.programming import Step

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


@pytest.mark.parametrize("name, unit, stores, slots, product", [
    ("gemmini", "matmul", ("scratchpad", "mesh", "accumulator"), (1, 64), "COMPUTE_PRELOADED"),
    ("mx_gemmini", "projection", ("scratchpad", None, "accumulator"), (None, None), None),
    ("atlas", "mxu0_matmul", ("mreg", "mxu_weight_slot", "mxu_accumulator_slot"), (2, 2), "VMATMUL_MXU0"),
])
def test_units_share_one_vocabulary(name, unit, stores, slots, product):
    target = load_target(DESIGNS / name / "spec")
    found = next(row for row in target.dot if row.name == unit)
    assert tuple(store and store.name for store in (found.operands.A, found.operands.W, found.operands.C)) == stores
    assert (found.weight_slots, found.accumulators) == slots
    assert product is None and found.loop or found.first_product.instruction is target.isa[product]


def test_atlas_timing_matches_the_upstream_design_trackers():
    # Read from the upstream design description's build(tile=32) at the same RTL revision.
    target = load_target(DESIGNS / "atlas/spec")
    for engine, mapping in enumerate(target.dot):
        assert mapping.transpose_weights
        steps = mapping.load_weights, mapping.load_seed, mapping.first_product, mapping.next_product, mapping.readout
        names = "VMATPUSH_W", "VMATPUSH_ABF16", "VMATMUL", "VMATMUL_ACC", "VMATPOP_BF16"
        for step, name in zip(steps, names, strict=True):
            assert step.instruction is target.isa[f"{name}_MXU{engine}"]
    timing = load_design(DESIGNS / "atlas/spec").software["timing"]
    fields = ("first_result_cycles", "last_result_cycles", "weight_read_cycles", "tracker_depth")
    assert {name: tuple(unit[field] for field in fields) for name, unit in timing["mappings"].items()} == {
        "mxu0_matmul": (64, 95, 63, 3), "mxu1_matmul": (4, 35, 32, 2)}
    assert (timing["issue_period"], timing["transfers"]) == (1, {"VLOAD": 35, "VSTORE": 35})


def test_a_step_refuses_a_field_its_instruction_lacks():
    gemmini, atlas = (load_target(DESIGNS / name / "spec").isa for name in ("gemmini", "atlas"))
    with pytest.raises(ValueError, match="MVOUT mvout has no field weight_slot"):
        Step(gemmini["MVOUT"], "mvout", weight_slot=0)
    with pytest.raises(ValueError, match="VLOAD has no field accumulator"):
        Step(atlas["VLOAD"], accumulator="accumulator")


@pytest.mark.parametrize("change", [
    {"issue_period": 0}, {"transfers": {"VLOADX": 35}}, {"mappings": {"mxu9_matmul": {}}},
])
def test_wrong_timing_is_refused(change):
    design = load_design(DESIGNS / "atlas/spec")
    with pytest.raises(ValueError, match="timing"):
        replace(design, software={**design.software, "timing": {**design.software["timing"], **change}})
