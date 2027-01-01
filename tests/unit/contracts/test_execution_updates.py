"""Host writes to store-visible state on an independent two-command controller."""

import pytest

from merlin.contracts.architecture import Execution
from merlin.contracts.isa.issue_rules import disabled
from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    family,
    packed,
    word,
)


def test_ordered_writers_are_distinct_from_dispatch_time_changes():
    class Layout:
        rocc = word(0x0B)
        SET = Command(1, rs1=packed(partial=1, value=5))
        CLEAR = Command(2, SourceRegisters())
        OLD = Command(3, SourceRegisters())

    class Control(InstructionCatalog, encoding=Layout):
        OLD = disabled("No longer available")

        @family
        def settings(self, op):
            self.command(op.SET, "Update the destination")
            self.command(op.CLEAR, "Clear pending status")

    isa = Control()
    destination = {"destination": (isa.step("SET", partial=0),)}
    flag = {"flag": (isa.step("CLEAR"),)}

    def updates(*steps):
        return Execution.fenced(isa, ingress="host", source="test", ordered={"state": steps}, visibility="Fence")

    protocol = Execution.fenced(
        isa, ingress="host", source="test", ordered=destination, dispatched=flag, visibility="Wait for host visibility."
    ).protocol
    assert protocol["retirement"] == "fence_before_host_observation"
    assert protocol["store_updates"] == {
        "source": "test",
        "ordered": {"destination": [{"instruction": "SET", "form": "set", "when": {"partial": 0}}]},
        "dispatched": {"flag": [{"instruction": "CLEAR", "form": "clear", "when": {}}]},
    }
    with pytest.raises(ValueError, match="both ordered"):
        Execution.fenced(isa, ingress="host", source="test", ordered=destination, dispatched=destination, visibility="Fence")
    with pytest.raises(ValueError, match="unavailable"):
        updates(isa.step("OLD"))
    with pytest.raises(ValueError, match="guard"):
        updates(isa.step("SET", partial=2))
    with pytest.raises(ValueError, match="at least one writer"):
        updates()
