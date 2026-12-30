"""One bounds check for every data-mover command a pass emits.

A design states each data mover's command-row limits in its software view
(``sw.transfers.<mover>.<load|store>``), and the hardware facts document carries them under
``facts.transfers``. A pass that emits transfers resolves the bound of its direction
here, from the facts, and checks every row it emits against it. A caller may
choose a narrower width; no caller-supplied number can widen the bound.
"""

from __future__ import annotations

from dataclasses import dataclass

from merlin.compiler.hardware.isa.spec import resolve_fact_integer
from merlin.contracts.hardware import facts as hardware_facts
from merlin.contracts.hardware.facts import TRANSFER_DIRECTIONS, TRANSFER_LIMITS


class TransferBoundsError(ValueError):
    """An emitted transfer row breaks its data mover's stated bound."""


@dataclass(frozen=True)
class TransferBounds:
    """A data mover's bound on one command row in one direction, resolved from hardware facts.

    A command moves at most ``max_row_bytes`` per row. Row lengths are whole multiples of
    ``size_multiple`` and host addresses of ``address_multiple``; a mover may restrict either
    without the other. A load moves host bytes into local storage and a store moves them back.
    Build it with :func:`resolve_transfer_bounds`.
    """

    mover: str
    direction: str
    max_row_bytes: int
    size_multiple: int
    address_multiple: int

    def __post_init__(self):
        if (
            type(self.mover) is not str
            or not self.mover.isidentifier()
            or self.direction not in TRANSFER_DIRECTIONS
            or any(type(getattr(self, field)) is not int or not 0 < getattr(self, field) < 2**63
                   for field in TRANSFER_LIMITS)
            or self.max_row_bytes % self.size_multiple
        ):
            raise ValueError("transfer bounds need a named mover, a direction and positive aligned limits")

    def _fact(self, field):
        return f"(facts.transfers.{self.mover}.{self.direction}.{field})"

    def check_row(self, row_bytes, *, address=None, what="transfer row"):
        """Return ``row_bytes`` when one command row of that length (at ``address``) is legal."""
        if type(row_bytes) is not int or row_bytes <= 0:
            raise TransferBoundsError(f"{what} needs a positive integer byte length, not {row_bytes!r}")
        if row_bytes > self.max_row_bytes:
            raise TransferBoundsError(
                f"{what} of {row_bytes} B exceeds the {self.mover} {self.direction} bound of "
                f"{self.max_row_bytes} B per row {self._fact('max_row_bytes')}"
            )
        if row_bytes % self.size_multiple:
            raise TransferBoundsError(
                f"{what} of {row_bytes} B is not a multiple of the {self.mover} {self.direction} size unit of "
                f"{self.size_multiple} B {self._fact('size_multiple')}"
            )
        if address is not None and (type(address) is not int or address % self.address_multiple):
            raise TransferBoundsError(
                f"{what} at {address!r} is not aligned to {self.address_multiple} B {self._fact('address_multiple')}"
            )
        return row_bytes

    def max_columns(self, element_bytes, tile_columns=1):
        """The widest row of whole ``tile_columns`` groups of ``element_bytes`` elements; 0 when none fits."""
        if any(type(v) is not int or v <= 0 for v in (element_bytes, tile_columns)):
            raise ValueError("transfer columns need positive element and tile widths")
        group = element_bytes * tile_columns
        widest = self.max_row_bytes // group * tile_columns
        while widest and widest * element_bytes % self.size_multiple:
            widest -= tile_columns
        return widest


def resolve_transfer_bounds(facts, mover, direction):
    """The bounds of ``mover`` for ``direction`` in hardware facts (a document or :class:`HardwareFacts`);
    an absent mover is refused."""
    if isinstance(facts, hardware_facts.HardwareFacts):
        facts = facts.document
    document = hardware_facts.check(facts)
    return TransferBounds(mover, direction, *(
        resolve_fact_integer(
            {"fact": ["facts", "transfers", mover, direction, field]},
            document,
            label=f"transfer bounds of {mover} {direction} {field}",
            minimum=1,
        )
        for field in TRANSFER_LIMITS
    ))


__all__ = ["TransferBounds", "TransferBoundsError", "resolve_transfer_bounds"]
