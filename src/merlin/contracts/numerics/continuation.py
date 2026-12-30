"""Separate an operand panel from the ordered updates to its accumulator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

from ..views import Record

if TYPE_CHECKING:
    from ..dialects.virtual import VirtualTileSignature


@dataclass(frozen=True)
class Segment:
    """Half-open K range and how it consumes the previous accumulator."""

    start: int
    stop: int
    carry: Literal["initial", "resident", "seed", "add_result"]


@dataclass(frozen=True)
class ReductionOrder:
    """A fold over consecutive groups, each rounded into the running accumulator."""

    panel_k: int
    update_k: int
    scale_k: int | None
    accumulator: str
    operation: Literal["add_scaled_partial", "rounded_mac", "seeded_dot"]
    seed_operand: bool

    def __post_init__(self) -> None:
        widths = (self.panel_k, self.update_k) + (() if self.scale_k is None else (self.scale_k,))
        if (any(type(k) is not int or k < 1 for k in widths) or self.panel_k % self.update_k
                or self.scale_k is not None and (self.panel_k % self.scale_k or self.scale_k % self.update_k)):
            raise ValueError("a reduction requires complete update and scale groups")
        if (self.operation not in ("add_scaled_partial", "rounded_mac", "seeded_dot")
                or (self.operation == "add_scaled_partial") != (self.scale_k is not None)
                or type(self.seed_operand) is not bool or not self.accumulator):
            raise ValueError("inconsistent accumulator contract")

    def record(self) -> Record:
        return {**asdict(self), "updates_per_panel": self.panel_k // self.update_k}

    def check(self, k: int, parts: Sequence[Segment]) -> Record:
        """Check ordered, whole panels. Placement and actual forwarding require separate evidence."""
        if type(k) is not int or k < 1 or not parts:
            raise ValueError("expected a positive reduction and at least one segment")
        cursor = 0
        for index, part in enumerate(parts):
            if (type(part.start) is not int or type(part.stop) is not int or
                    not cursor == part.start < part.stop <= k):
                raise ValueError(f"segment {index} breaks ordered K coverage at {cursor}")
            if part.stop % self.panel_k:
                raise ValueError(f"segment {index} cuts a panel without a padding or repacking proof")
            if index == 0:
                if part.carry != "initial":
                    raise ValueError("first segment must use the declared initial accumulator")
            elif part.carry == "seed":
                if not self.seed_operand:
                    raise ValueError("tile ABI has no accumulator input")
            elif part.carry == "add_result":
                if self.operation != "add_scaled_partial" or part.stop - part.start != self.update_k:
                    raise ValueError(f"adding a fresh result changes the reduction tree at K={cursor}")
            elif part.carry != "resident":
                raise ValueError(f"segment {index} lost the running accumulator")
            cursor = part.stop
        if cursor != k:
            raise ValueError(f"incomplete reduction through K={cursor}, expected {k}")
        return {"scope": "update_order_only", "updates": k // self.update_k,
                "carry_edges": [asdict(p) for p in parts[1:]]}


def order(tile: VirtualTileSignature | None, policy: Record, profile: Record) -> ReductionOrder | None:
    """Project only the admitted physical evaluators. A dtype alone says nothing about order."""
    if tile is None or tile.result != "bf16":
        return None
    k = tile.mnk[2]
    if tile.lane_precision:
        return ReductionOrder(k, len(tile.lane_precision), profile["scale_block"], tile.result,
                              "add_scaled_partial", tile.seeded)
    if tile.seeded and policy.get("reduction_order") == "index_sequential":
        if policy.get("reduction_cadence") == "per_step":
            return ReductionOrder(k, 1, None, tile.result, "rounded_mac", True)
        if policy.get("reduction_cadence") == "per_instruction":
            return ReductionOrder(k, k, None, tile.result, "seeded_dot", True)
    return None
