"""Check a straight-line word image with resolved row effects and encoded delays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from merlin.contracts.hardware.bank_ports import BankPort
from merlin.contracts.isa.bank_schedule import BankSchedule
from merlin.contracts.isa.setting_effects import schedule_words
from merlin.contracts.views import Record


class ScalarAccesses:
    """Share the same physical byte address across replay, copy tracking and bank timing."""

    def __init__(self, port: BankPort) -> None:
        self.port = port
        self.addresses: dict[int, int] = {}
        self.pending: dict[int, Record] = {}
        self.written: dict[int, Record] = {}

    def observe(self, effects: Record) -> None:
        if (tag := effects.get("completes")) is not None:
            self.pending.pop(tag, None)
        if (tag := effects.get("issues")) is not None:
            self.pending[tag] = effects

    def address(self, pc: int, address: int, size: int, write: bool) -> int:
        port = self.port
        address = port.scalar_address(address, size)
        first, end = address // port.row_bytes, (address + size - 1) // port.row_bytes + 1
        for tag, effects in self.pending.items():
            rows = effects["local_writes"]
            if write:
                rows = rows + effects["local_reads"]
            for region in rows:
                lo, hi = region["rows"]
                if region["memory"] == port.memory and first < hi and lo < end:
                    raise ValueError(f"{port.memory}: scalar access overlaps pending channel {tag}")
        self.addresses[pc] = address
        if write:
            for row in range(first, end):
                self.written[row] = {"pc": pc, "memory": port.memory, "rows": [row, row + 1]}
        return address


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
