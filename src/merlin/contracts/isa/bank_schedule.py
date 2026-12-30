"""Check physical row-port occupancy independently of tagged data completion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from ..hardware.bank_ports import BankPort, Occupancy
from ..views import Record


@dataclass(frozen=True, order=True)
class _Interval:
    begin: int
    end: int
    pc: int


@dataclass
class Access:
    pc: int
    bank: int
    use: Occupancy
    calendar: list[_Interval]
    conflicts: list[int] = field(default_factory=list)

    def ready(self, issue: int) -> int:
        """A later issue may fit before an older, longer-latency access."""
        start = issue + self.use.after
        for reservation in self.calendar:
            if start + self.use.cycles <= reservation.begin:
                break
            if start < reservation.end:
                self.conflicts.append(reservation.pc)
                start = reservation.end
        return start - self.use.after

    def book(self, issue: int) -> Record:
        start = issue + self.use.after
        end = start + self.use.cycles
        self.calendar.append(_Interval(start, end, self.pc))
        self.calendar.sort()
        return {"number": self.bank, "cycles": [start, end], "blocked_by": self.conflicts}


class BankSchedule:
    """Join single-issue word PCs to resolved effects. Reject lost or ambiguous addresses."""

    def __init__(self, port: BankPort, events: Iterable[Record], *,
                 scalar_bytes: Mapping[int, int] | None = None) -> None:
        self.port = port
        self.scalar_bytes = scalar_bytes or {}
        self.addresses: dict[int, tuple[str, int]] = {}
        self.calendar: dict[int, list[_Interval]] = defaultdict(list)
        for event in events:
            name, pc = event["name"], event["pc"]
            effects = event.get("effects", {})
            rows = [region["rows"] for key in ("local_reads", "local_writes")
                    for region in effects.get(key, ()) if region["memory"] == port.memory]
            if not rows and name not in port.uses:
                continue
            if name not in port.uses:
                raise ValueError(f"{name} at word {pc} accesses {port.memory} without a port reservation")
            if pc in self.addresses or len(rows) != 1 or effects.get("unknown"):
                raise ValueError(f"{name} at word {pc} needs one resolved {port.memory} access")
            self.addresses[pc] = name, port.bank(*rows[0])

    def access(self, pc: int, instruction: str, cycle: int) -> Access | None:
        if instruction not in self.port.uses and pc not in self.addresses:
            return None
        if pc in self.scalar_bytes and pc not in self.addresses:
            bank = self.port.scalar_bank(self.scalar_bytes[pc])
        elif pc in self.addresses and self.addresses[pc][0] == instruction:
            _, bank = self.addresses.pop(pc)
        else:
            raise ValueError(f"{instruction} at word {pc} lacks a matching {self.port.memory} effect")
        calendar = self.calendar[bank]
        calendar[:] = [r for r in calendar if r.end > cycle]
        return Access(pc, bank, self.port.uses[instruction], calendar)

    def finish(self) -> None:
        if self.addresses:
            raise ValueError(f"bank observations past the word stream at {min(self.addresses)}")
