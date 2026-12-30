"""Every design's software target answers the same questions from its own instructions and storage."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_target
from merlin.contracts.isa.setting_effects import schedule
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
    {"register_holds": {"VLOADX": {"destination": 1}}}, {"register_holds": {"VLOAD": {"rs1": 1}}},
    {"register_holds": {"VLOAD": {"destination": 0}}},
])
def test_wrong_timing_is_refused(change):
    design = load_design(DESIGNS / "atlas/spec")
    with pytest.raises(ValueError, match="timing"):
        replace(design, software={**design.software, "timing": {**design.software["timing"], **change}})


def test_issue_accounts_for_register_spans_readers_and_instruction_positions():
    def access(name, mode, span=1, wait=True):
        operand = dict(field="r", register_file="window", access=mode, span=span, wait_for_readers=wait)
        return dict(id=name, operands=[{"name": "r"}], operand_domains=[], register_operands=[operand])

    isa = dict(state={"window": dict(count=4, wraps=True)}, instructions=[
        access("pair", "write", 2), access("use", "read"), access("replace", "write", wait=False)])
    timing = {"register_holds": {"pair": {"r": 7}, "use": {"r": 5}}, "issue_period": 2}
    pair, use = ("pair", {"r": 3}), ("use", {"r": 0})
    for second in (pair, use):
        with pytest.raises(ValueError, match="issue at 6 before ready at 7"):
            list(schedule(isa, [pair, second], steps=[0, 3], timing=timing))
        assert list(schedule(isa, [pair, second], steps=[0, 4], timing=timing))[-1]["issue"] == 8
    assert list(schedule(isa, [use, pair], timing=timing, interlocked=True))[-1]["stalls"] == 3
    assert list(schedule(isa, [use, ("replace", {"r": 0})], timing=timing))[-1]["issue"] == 2
    with pytest.raises(ValueError, match="increasing"):
        list(schedule(isa, [pair, use], steps=[1, 1], timing=timing))
    isa["state"]["window"]["wraps"] = False
    with pytest.raises(ValueError, match="storage boundary"):
        list(schedule(isa, [pair], timing=timing))


def test_same_slot_numbers_on_separate_units_do_not_alias():
    design = load_design(DESIGNS / "atlas/spec")
    product = "VMATMUL_MXU0", dict(activation=0, weight_slot=0, accumulator=0)
    for engine, distance in ((0, 64), (1, 1)):
        pop = f"VMATPOP_BF16_MXU{engine}", dict(destination=2, accumulator=0)
        rows = list(schedule(design.isa, [product, pop], timing=design.software["timing"], interlocked=True))
        assert rows[-1]["issue"] == distance
