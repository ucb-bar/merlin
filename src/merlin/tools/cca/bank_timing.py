"""Check a straight-line word image with resolved row effects and encoded delays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from merlin.contracts.hardware.bank_ports import BankPort
from merlin.contracts.isa.bank_schedule import BankSchedule
from merlin.contracts.isa.setting_effects import schedule_words
from merlin.contracts.views import Record


def bank_timing(isa: Record, port: BankPort, events: Sequence[Record], words: Sequence[int],
                scalar_bytes: Mapping[int, int] | None = None) -> Record:
    """Project minimum issue separations. An unobserved wait contributes no extra cycles."""
    scope = {"memory": port.memory, "scope": "single_issue_with_encoded_delays_and_no_external_stalls"}
    try:
        banks = BankSchedule(port, events, scalar_bytes=scalar_bytes)
        checks = []
        for pc, stamp in enumerate(schedule_words(isa, words, interlocked=True, banks=banks)):
            if "bank" in stamp:
                checks.append({"pc": pc, **stamp})
    except ValueError as error:
        return {**scope, "status": "unresolved", "reason": str(error)}
    blocked = [s for s in checks if s["bank"]["blocked_by"]]
    return {**scope, "status": "requires_stalls" if blocked else "no_conflict",
            "accesses": len(checks), "conflicts": len(blocked), "checks": checks}
