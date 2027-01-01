"""Active lanes for structured branches and blocking collectives in an observed execution."""

from dataclasses import dataclass
from typing import Literal

from .lanes import SIMD, Activity


@dataclass(frozen=True)
class SharedPool:
    """One aligned, nonoverlapping interval of shared bytes per resident block."""

    capacity: int
    alignment: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n <= 0 for n in (self.capacity, self.alignment)):
            raise ValueError("expected positive shared memory capacity and allocation alignment")

    def stride(self, size: int) -> int:
        if type(size) is not int or size < 0:
            raise ValueError("expected nonnegative shared bytes")
        stride = (size + self.alignment - 1) // self.alignment * self.alignment
        if stride > self.capacity:
            raise ValueError("block exceeds shared memory after alignment")
        return stride


@dataclass(frozen=True)
class BlockLimits:
    """Warp occupancy is per core. A barrier may share its counter across cores."""

    max_warps: int
    barrier_ids: int
    max_participants: int
    shared: SharedPool | None = None
    barrier_scope: Literal["core", "cluster"] = "core"
    rename_slots: int | None = None  # Distinct writable (warp, file, register) names per core until reset.

    def __post_init__(self) -> None:
        if any(type(x) is not int or x <= 0 for x in (self.max_warps, self.barrier_ids, self.max_participants)):
            raise ValueError("expected positive launch and barrier limits")

        if self.shared is not None and not isinstance(self.shared, SharedPool):
            raise ValueError("invalid shared pool")
        if self.barrier_scope not in ("core", "cluster"):
            raise ValueError("unknown barrier sharing scope")
        if self.rename_slots is not None and (type(self.rename_slots) is not int or self.rename_slots <= 0):
            raise ValueError("expected a positive number of rename slots")

    def resident_limit(self, warps: int, shared_bytes: int) -> int:
        """Upper bound under just the warp and shared memory constraints."""
        self.check(warps)
        if type(shared_bytes) is not int or shared_bytes < 0:
            raise ValueError("expected nonnegative shared bytes")
        limit = self.max_warps // warps
        if not shared_bytes:
            return limit
        if self.shared is None:
            raise ValueError("unspecified shared capacity")
        return min(limit, self.shared.capacity // self.shared.stride(shared_bytes))

    def check(self, warps: int) -> None:
        if type(warps) is not int or not 1 <= warps <= self.max_warps:
            raise ValueError("invalid warp occupancy")

    def barrier(self, warps: int, slot: int, participants: tuple[int, ...], *, cores: int = 1) -> "Rendezvous":
        self.check(warps)
        if type(cores) is not int or cores < 1 or (cores > 1 and self.barrier_scope != "cluster"):
            raise ValueError("barrier scope does not cover the participating cores")
        if type(slot) is not int or not 0 <= slot < self.barrier_ids:
            raise ValueError("invalid barrier ID")
        if (len(participants) > self.max_participants
                or any(type(p) is not int or p >= warps * cores for p in participants)):
            raise ValueError("barrier exceeds active warp set")
        return Rendezvous(participants)


@dataclass(frozen=True)
class LanePredicate:
    """One selected bit in each lane, optionally with a replacement mask on empty selection."""

    bit: int
    fallback: bool = False

    def __post_init__(self) -> None:
        if type(self.bit) is not int or self.bit < 0 or type(self.fallback) is not bool:
            raise ValueError("expected a predicate bit and fallback policy")


@dataclass(frozen=True)
class Warp:
    """A SIMT group. Structured divergence requires an explicit policy."""

    width: int
    stack_depth: int = 0
    first: Literal["taken", "smaller", "larger"] | None = None
    simd: SIMD | None = None
    block: BlockLimits | None = None
    selection: LanePredicate | None = None
    uniform_frame: bool = False
    leader: Literal["first", "last"] | None = None
    branch: Literal["leader", "any"] | None = None

    def threads(self, warps: int) -> int:
        if self.block is None:
            raise ValueError("unspecified block geometry")
        self.block.check(warps)
        return warps * self.width

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width < 1 or type(self.stack_depth) is not int or self.stack_depth < 0:
            raise ValueError("invalid lane width or divergence stack depth")
        if self.leader not in (None, "first", "last"):
            raise ValueError("expected the first or last active lane as warp leader")
        if self.branch not in (None, "leader", "any") or self.branch == "leader" and self.leader is None:
            raise ValueError("conditional branches require an explicit leader or any active lane")
        if self.block is not None and not isinstance(self.block, BlockLimits):
            raise TypeError("expected block limits")
        if self.simd is not None and not isinstance(self.simd, SIMD):
            raise TypeError("expected a SIMD datapath")
        if self.selection is not None and not isinstance(self.selection, LanePredicate):
            raise TypeError("expected a lane predicate")
        if type(self.uniform_frame) is not bool or self.uniform_frame and not self.stack_depth:
            raise ValueError("saving uniform branches requires a divergence stack")
        if self.first is None and self.stack_depth:
            raise ValueError("a divergence stack needs a branch order")
        if self.first not in (None, "taken", "smaller", "larger"):
            raise ValueError("unknown branch order")

    def leader_index(self, active: int) -> int:
        if not Activity(self.width, active).active or self.leader is None:
            raise ValueError("no active lane or unspecified warp leader")
        return (active & -active).bit_length() - 1 if self.leader == "first" else active.bit_length() - 1

    def branch_lanes(self, active: int) -> tuple[int, ...]:
        """A conditional transfer redirects if any participating comparison succeeds."""
        if self.branch == "leader":
            return (self.leader_index(active),)
        if self.branch != "any" or not Activity(self.width, active).active:
            raise ValueError("missing branch policy or empty warp")
        return tuple(i for i in range(self.width) if active >> i & 1)

    def predicate(self, active: int, values: tuple[int, ...], *,
                  invert: bool = False, fallback: int | None = None) -> int:
        """Select one bit per active thread. An optional empty-mask replacement may reactivate lanes."""
        if self.selection is None:
            raise ValueError("unspecified lane predicate")
        bit = self.selection.bit
        if (len(values) != self.width or any(type(x) is not int for x in values)
                or type(invert) is not bool):
            raise ValueError("expected integer lane values and a predicate bit")
        if fallback is not None:
            if not self.selection.fallback or type(fallback) is not int:
                raise ValueError("unexpected fallback register")
            fallback &= (1 << self.width) - 1
        mask = sum((((x >> bit) & 1) ^ invert) << i for i, x in enumerate(values))
        selected, _ = Activity(self.width, active).partition(mask)
        return selected if selected or fallback is None else fallback

    def partition(self, active: int, predicate: int) -> tuple[int, int]:
        """Inactive lanes remain inactive even if their predicate is true. Ties go to taken."""
        if self.first is None:
            raise ValueError("structured divergence is unspecified")
        if active == 0:
            raise ValueError("empty active warp")
        yes, no = Activity(self.width, active).partition(predicate)
        if not yes or not no:
            return active, 0
        difference = yes.bit_count() - no.bit_count()
        if self.first == "smaller" and difference > 0 or self.first == "larger" and difference < 0:
            return no, yes
        return yes, no


@dataclass
class _Branch:
    marker: int
    original: int
    deferred: int
    resumed: bool = False


class MaskTrace:
    """A split returns a logical stack depth. Divergent paths each reach the same join."""

    def __init__(self, group: Warp, active: int) -> None:
        group.partition(active, 0)
        self.group = group
        self.active = active
        self._stack: list[_Branch] = []
        self._depth = 0

    @property
    def activity(self) -> Activity:
        return Activity(self.group.width, self.active)

    @property
    def depth(self) -> int:
        """Physical stack occupancy, including uniform splits when they allocate a frame."""
        return self._depth

    def split(self, predicate: int) -> int:
        first, deferred = self.group.partition(self.active, predicate)
        occupies = bool(deferred) or self.group.uniform_frame
        if occupies and self._depth >= self.group.stack_depth:
            raise ValueError("divergence stack full")
        marker = self._depth
        # The witness remembers uniform joins even on machines which skip the physical push.
        self._stack.append(_Branch(marker, self.active, deferred))
        self._depth += occupies
        self.active = first
        return marker

    def join(self, marker: int) -> bool:
        """Return true when reconverged, false when execution must visit the other path."""
        if not self._stack or type(marker) is not int or self._stack[-1].marker != marker:
            raise ValueError("unmatched join")
        branch = self._stack[-1]
        if branch.deferred and not branch.resumed:
            self.active = branch.deferred
            branch.resumed = True
            return False
        self._stack.pop()
        self._depth = marker
        self.active = branch.original
        return True

    def finish(self) -> None:
        if self._stack:
            raise ValueError("unfinished branch paths")


class Rendezvous:
    """One reusable synchronous barrier with an explicit, fixed participant set."""

    def __init__(self, participants: tuple[int, ...]) -> None:
        if (not participants or len(set(participants)) != len(participants)
                or any(type(i) is not int or i < 0 for i in participants)):
            raise ValueError("expected distinct participant IDs")
        self.participants = frozenset(participants)
        self.waiting: set[int] = set()
        self.phase = 0

    def arrive(self, participant: int, phase: int) -> bool:
        if type(phase) is not int or phase != self.phase:
            raise ValueError("unexpected barrier phase")
        if type(participant) is not int or participant not in self.participants or participant in self.waiting:
            raise ValueError("unknown or duplicate barrier participant")
        self.waiting.add(participant)
        if self.waiting != self.participants:
            return False
        self.waiting.clear()
        self.phase += 1
        return True

    def finish(self) -> None:
        if self.waiting:
            raise ValueError(f"missing barrier participants {sorted(self.participants - self.waiting)}")
