"""Bounded residency of an immutable operand across repeated consumers.

The caller establishes invariance over the reuse scope and supplies physical
capacity and code expansion limits. This plan changes operand transport only:
it grants no reordering, arithmetic change, or alias with a writable buffer.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class OperandReuse:
    tile_count: int
    tile_bytes: int
    consumers: int

    @property
    def resident_bytes(self) -> int:
        return self.tile_count * self.tile_bytes

    @property
    def avoided_read_bytes(self) -> int:
        return self.resident_bytes * (self.consumers - 1)


def plan_operand_reuse(
    *, tile_count: int, tile_bytes: int, consumers: int, capacity_bytes: int, max_tiles: int
) -> OperandReuse | None:
    """Retain one complete invariant operand when reuse fits both limits.

    Partial residency requires a separate ordered panel schedule. Refusing
    this candidate does not prove that another transport schedule cannot fit.
    Target allocation, initialization and memory proofs remain mandatory.
    """
    for name, value in (("tile_count", tile_count), ("tile_bytes", tile_bytes), ("consumers", consumers)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("capacity_bytes", capacity_bytes), ("max_tiles", max_tiles)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    plan = OperandReuse(tile_count, tile_bytes, consumers)
    if consumers < 2 or tile_count > max_tiles or plan.resident_bytes > capacity_bytes:
        return None
    return plan


def shared_rhs_heads(repeated_heads: int, rows: int, row_capacity: int) -> int:
    """Fit consecutive heads sharing a proved RHS into one physical row tile.

    A divisor of the repetition count prevents a tile crossing a RHS boundary.
    A single head may span multiple tiles under the caller's ordinary schedule.
    """
    if any(type(size) is not int or size <= 0 for size in (repeated_heads, rows, row_capacity)):
        raise ValueError("head count, rows and row capacity must be positive integers")
    for heads in range(min(repeated_heads, row_capacity // rows), 1, -1):
        if repeated_heads % heads == 0:
            return heads
    return 1


def can_forward_private_ports(produced, consumed, intervening_writes=()):
    """Check physical transport for an ordered, single-consumer private edge.

    Ports are (address, byte count, representation) triples in value order.
    The caller proves ownership and completion before consumption. Every write
    before the consumer reads its inputs must be included as (address, size).
    """
    produced, consumed = tuple(produced), tuple(consumed)
    writes = tuple(intervening_writes)
    if not produced or produced != consumed:
        return False
    spans = sorted((address, size) for address, size, _ in produced)
    if any(type(a) is not int or type(n) is not int or a < 0 or n <= 0 for a, n in (*spans, *writes)):
        return False
    if any(a + n > b for (a, n), (b, _) in zip(spans, spans[1:])):
        return False
    return all(a + n <= b or b + m <= a for a, n in spans for b, m in writes)
