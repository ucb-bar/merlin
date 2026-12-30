"""Blocking local rendezvous with a context and barrier index packed into one register."""

from __future__ import annotations

from dataclasses import dataclass

from ..hardware.divergence import BlockLimits
from ..views import Record
from .fields import OperandField
from .lane_ops import register_layout


@dataclass(frozen=True)
class LocalBarrier:
    """Low context bits, followed by an optionally separated local barrier number."""

    selector: str
    count: str
    id_shift: int
    drains: tuple[str, ...] = ()
    contexts: int = 1
    slots: int | None = None

    def __post_init__(self) -> None:
        if (type(self.id_shift) is not int or self.id_shift < 0 or self.selector == self.count
                or type(self.contexts) is not int or self.contexts <= 0
                or self.slots is not None and (type(self.slots) is not int or self.slots <= 0)
                or not isinstance(self.drains, tuple)
                or any(not isinstance(x, str) or not x.isidentifier() for x in (self.selector, self.count, *self.drains))
                or len(self.drains) != len(set(self.drains))):
            raise ValueError("invalid local barrier fields or drain inputs")

    @property
    def description(self) -> str:
        return "Wait for all declared participants at the selected local barrier."

    def record(self) -> Record:
        return {"selector": self.selector, "count": self.count, "id_shift": self.id_shift,
                "contexts": self.contexts, "slots": self.slots, "drains": list(self.drains)}

    def check(self, limits: BlockLimits, xlen: int) -> None:
        slots = self.slots or limits.barrier_ids
        if (self.contexts > limits.max_warps or slots > limits.barrier_ids
                or self.id_shift < (self.contexts - 1).bit_length()
                or self.id_shift + (slots - 1).bit_length() > xlen):
            raise ValueError("local barrier fields overlap or exceed register width")

    def indices(self, raw: int, limits: BlockLimits, xlen: int) -> tuple[int, int]:
        self.check(limits, xlen)
        if type(raw) is not int or not 0 <= raw < 1 << xlen:
            raise ValueError("invalid barrier register")
        slot = raw >> self.id_shift
        context = raw - (slot << self.id_shift)
        if not 0 <= context < self.contexts or not 0 <= slot < (self.slots or limits.barrier_ids):
            raise ValueError("noncanonical local barrier selector")
        return context, slot

    @classmethod
    def read(cls, mode: Record) -> LocalBarrier:
        try:
            row = mode["local_barrier"]
            rule = cls(row["selector"], row["count"], row["id_shift"], tuple(row["drains"]),
                       row["contexts"], row["slots"])
            fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
            ports = mode["register_operands"]
            if (row != rule.record() or len(ports) != 2 or {p["field"] for p in ports} != set(fields)
                    or set(fields) != {rule.selector, rule.count} or any(p["access"] != "read" for p in ports)
                    or any(k in mode for k in ("mask_control", "lane_operation", "lane_transfer", "payloads",
                                                "vector_operation", "vector_transfer", "scalar"))):
                raise ValueError("expected exactly two register reads")
            register_layout(ports, fields)
            return rule
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid local barrier ({error})") from error
