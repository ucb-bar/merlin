"""The instructions a design forbids its compilers to emit (``software.forbidden_instructions``)."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.forbidden import ForbiddenInstruction, forbidden, instruction_uses, refuse, violations

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"
LOOPS = {"LOOP_WS", "LOOP_WS_CONFIG_BOUNDS", "LOOP_WS_CONFIG_ADDRS_AB", "LOOP_WS_CONFIG_ADDRS_DC",
         "LOOP_WS_CONFIG_STRIDES_AB", "LOOP_WS_CONFIG_STRIDES_DC", "LOOP_WS_CONFIG_SPAD_AB", "LOOP_WS_CONFIG_SPAD_C",
         "LOOP_CONV_WS", *(f"LOOP_CONV_WS_CONFIG_{i}" for i in range(1, 7))}


def gemmini():
    return load_design(DESIGNS / "gemmini" / "spec")


def with_software(design, **changes):
    software = copy.deepcopy(design.software)
    software.update(changes)
    return replace(design, software=software)


def test_gemmini_forbids_its_hardware_loops_and_keeps_them_in_the_isa():
    design = gemmini()
    policy = forbidden(design)
    assert set(policy) == LOOPS
    assert {rule.source for rule in policy.values()} == {"software.forbidden_instructions.hardware_loop"}
    assert LOOPS <= {row["id"] for row in design.isa["instructions"]}
    assert not set(instruction_uses(design)) & LOOPS


@pytest.mark.parametrize("name", ["atlas", "mx_gemmini"])
def test_a_design_without_rules_forbids_nothing(name):
    assert forbidden(load_design(DESIGNS / name / "spec")) == {}


def test_uses_say_where_each_instruction_is_named():
    uses = instruction_uses(gemmini())
    assert uses["PRELOAD"] == ["software.mappings.matmul.stages[0] (load_weights)"]
    assert "software.readout_bindings.matmul.raw.bias_preload" in uses["MVIN"]
    scaled = instruction_uses(gemmini(), "matmul", "scaled")
    assert "MVIN" not in scaled and "CONFIG" in scaled


def test_refusal_names_the_instruction_where_it_is_used_and_the_rule():
    policy = forbidden(gemmini())
    with pytest.raises(ForbiddenInstruction, match=r"LOOP_WS at here is forbidden by "
                                                   r"software.forbidden_instructions.hardware_loop: LOOP_WS and"):
        refuse(policy, {"LOOP_WS": ["here"], "MVIN": ["there"]}, "a test")
    assert violations(policy, ["MVIN", "PRELOAD"]) == []
    refuse(policy, ["MVIN"], "a test")


@pytest.mark.parametrize("rules, message", [
    ({}, "non-empty dictionary"),
    ({"loops": {"instructions": ["NOT_AN_INSTRUCTION"], "reason": "x"}}, "not an instruction of the ISA"),
    ({"loops": {"instructions": ["LOOP_WS"], "reason": " "}}, "states its reason"),
    ({"loops": {"instructions": []}}, "exactly instructions and reason"),
    ({"a": {"instructions": ["LOOP_WS"], "reason": "x"}, "b": {"instructions": ["LOOP_WS"], "reason": "y"}},
     "in both a and b"),
    ({"not a name": {"instructions": ["LOOP_WS"], "reason": "x"}}, "identifiers"),
])
def test_invalid_rules_are_refused_when_the_design_is_read(rules, message):
    with pytest.raises(ValueError, match=message):
        with_software(gemmini(), forbidden_instructions=rules)
