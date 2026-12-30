"""Two independent queues can select in the same cycle without overriding dependencies."""

import pytest

from merlin.contracts.architecture import Execution, Halt, IssueSelectors
from merlin.contracts.hardware.schedule import Issue, place
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import RV32I, Commands, InstructionCatalog
from merlin.contracts.isa.transitions import wait


def test_selector_contention_and_dependency_are_separate_checks():
    ports = IssueSelectors(("decode", "copy"), source="Example arbitration logic")
    first = Issue("first", "issue.decode", start=0, occupancy=1, completion=4)
    other = Issue("other", "issue.copy", start=0, occupancy=1, completion=3)
    place({}, ports.resources, (first, other), ())
    with pytest.raises(ValueError, match="is busy"):
        place({}, ports.resources, (first, Issue("second", "issue.decode", 0, 1, 3)), ())
    with pytest.raises(ValueError, match="preceding completion"):
        place({}, ports.resources, (first, Issue("second", "issue.copy", 2, 1, 3, after=("first",))), ())
    with pytest.raises(ValueError, match="distinct"):
        IssueSelectors(("same", "same"), source="Example")


def test_scalar_instruction_cannot_become_a_completion_event():
    isa = InstructionCatalog()
    tag = bits("tag", 8, 7)
    ports = Commands.by(RV32I.custom(0x0B, function=(31, 29)), "function", SEND=0, DRAIN=1, NOP=2)
    op = isa.family(ports)
    op("SEND", "Send a transfer", operands=(tag,))
    op("DRAIN", "Wait for a tag", operands=(tag,))
    op("NOP", "Retire a scalar instruction")
    isa.issue.controller("DRAIN", wait(["SEND"], channel="tag"))

    def execution(command):
        return Execution.tagged(
            isa, wait=isa[command], ingress="host", ready="transfer", halt=Halt(0, 1, "host"),
            visibility="Platform-dependent", period=1, slot_bytes=8, imem_bytes=64, frame_bytes=8,
            frame_guard_bytes=0,
        )

    assert execution("DRAIN").protocol["wait_instructions"] == ["DRAIN"]
    with pytest.raises(ValueError, match="channel wait"):
        execution("NOP")
