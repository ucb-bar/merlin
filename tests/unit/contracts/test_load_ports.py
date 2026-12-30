"""Scalar request and response timing is shared across multiple destination files."""

from copy import deepcopy

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.issue_rules import IssueRules, LoadPort
from merlin.contracts.isa.policy import control_summary
from merlin.contracts.isa.setting_effects import schedule, validate

DESIGN = load_design("examples/designs/atlas/spec")
SCALE = ("SELD", dict(scale_register=1, rs1=0, immediate=0))
WORD = ("LW", dict(rd=2, rs1=0, immediate=0))
WRITE = ("ADDI", dict(rd=4, rs1=0, immediate=1))
GAP = ("DELAY", dict(cycles=1))


def issues(*commands):
    return [r["issue"] for r in schedule(DESIGN.isa, commands, interlocked=True)]


def test_requests_reuse_the_port_before_the_previous_value_becomes_visible():
    assert set(control_summary(DESIGN)["load_ports"]) == {"SELD", "LB", "LH", "LW", "LHU", "LBU"}
    assert issues(SCALE, WORD, SCALE) == [0, 3, 6]
    assert issues(WORD, WORD, ("SW", dict(rs1=0, rs2=2, immediate=0))) == [0, 3, 7]
    assert issues(WORD, ("LW", dict(rd=3, rs1=2, immediate=0))) == [0, 4]
    assert issues(SCALE, SCALE, ("SELI", dict(scale_register=1, scale_bits=127))) == [0, 3, 7]
    with pytest.raises(ValueError, match="LW: issue at 1 before ready at 3"):
        list(schedule(DESIGN.isa, [SCALE, WORD]))


def test_response_blocks_single_cycle_writes_to_other_registers_but_not_discarded_results():
    assert issues(SCALE, WRITE, WRITE, WRITE) == [0, 1, 2, 4]
    assert issues(SCALE, GAP, ("ADDI", dict(rd=0, rs1=0, immediate=0))) == [0, 1, 3]
    assert issues(WORD, GAP, ("SELI", dict(scale_register=0, scale_bits=127))) == [0, 1, 4]
    assert issues(WORD, ("ADDI", dict(rd=2, rs1=0, immediate=2))) == [0, 4]
    with pytest.raises(ValueError, match="register rs1"):
        issues(WORD, ("ADDI", dict(rd=2)))


def test_inconsistent_or_ambiguous_ports_are_invalid():
    with pytest.raises(ValueError, match="invalid load port"):
        LoadPort("shared", interval=True, writeback=0)
    with pytest.raises(ValueError, match="at least one"):
        IssueRules().load_port([], LoadPort("shared", interval=1, writeback=0))
    for name, change, message in (
        ("LW", dict(load_port=dict(name="scalar", interval=1, writeback=3)), "inconsistent"),
        ("LW", dict(load_port={}), "malformed"),
        ("SELD", dict(register_operands=[]), "one destination"),
    ):
        isa = deepcopy(DESIGN.isa)
        next(r for r in isa["instructions"] if r["id"] == name).update(change)
        with pytest.raises(ValueError, match=message):
            validate(isa, ["vmem"])
