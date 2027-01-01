"""Replay observed per-core queue drains, cache requests and per-warp retirements."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from merlin.contracts.isa.lane_memory import LaneFence

from .visibility import PrivateView

Phase = Literal["data", "fetch"]


@dataclass(frozen=True)
class Fence:
    warp: int
    pc: int
    instruction: str
    rule: LaneFence


@dataclass(frozen=True)
class Flush:
    """The exact waiters covered when a cache operation starts."""

    core: int
    serial: int
    phase: Phase
    spaces: tuple[str, ...]
    warps: frozenset[int]
    acquire: tuple[str, ...] = ()


class FenceQueue:
    """One serialized maintenance port. Ready observations come from outside replay.

    A data flush may release several waiting warps. A request accepted after
    the snapshot cannot consume its completion, even on the same clock edge.
    An instruction invalidation follows the data writeback on a two-stage path.
    """

    def __init__(self, core: int, *, view: PrivateView | None = None):
        if type(core) is not int or core < 0:
            raise ValueError("expected a core index")
        self.core = core
        self._view = view
        self._through: dict[int, int] = {}
        self._serial = 0
        self._requests: dict[int, Fence] = {}
        self._fetch: set[int] = set()
        self._done: set[int] = set()
        self.active: Flush | None = None

    @property
    def blocked(self) -> frozenset[int]:
        return frozenset(self._requests)

    @property
    def completed(self) -> frozenset[int]:
        return frozenset(self._done)

    def accept(self, request: Fence) -> None:
        if (type(request.warp) is not int or request.warp < 0 or type(request.pc) is not int or request.pc < 0
                or not isinstance(request.rule, LaneFence) or request.rule.selector is not None):
            raise ValueError("expected a warp, PC and fence rule")
        if request.warp in self._requests:
            raise ValueError("warp already has an outstanding fence")
        if self._view:
            self._through[request.warp] = self._view.issued
        self._requests[request.warp] = request

    def _key(self, wid: int) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], Phase]:
        if type(wid) is not int or wid not in self._requests or wid in self._done:
            raise ValueError("expected a waiting fence")
        rule = self._requests[wid].rule
        if wid in self._fetch:
            return (), (), (), "fetch"
        if rule.invalidate_fetch and not (rule.flush or rule.acquire):
            return rule.drains, (), (), "fetch"
        return rule.wait_inputs, rule.flush, rule.acquire, "data"

    def start(self, wid: int, *, empty: Mapping[str, bool]) -> Flush | None:
        """Validate the observed drain. A drain-only instruction owes no cache response."""
        key = self._key(wid)
        drains, spaces, acquire, phase = key
        if empty.keys() != set(drains) or any(type(v) is not bool for v in empty.values()):
            raise ValueError("missing or unknown queue observations")
        if not all(empty.values()):
            raise ValueError("required queues have not drained")
        if phase == "data" and not (spaces or acquire):
            self._done.add(wid)
            return None
        if self.active:
            raise ValueError("cache maintenance port busy")
        warps = {wid}
        if self._requests[wid].rule.coalesce:
            warps.update(w for w, request in self._requests.items() if w not in self._done
                         and request.rule.coalesce and self._key(w) == key)
        self._serial += 1
        self.active = Flush(self.core, self._serial, phase, spaces, frozenset(warps), acquire)
        return self.active

    def complete(self, batch: Flush) -> None:
        if self.active is None or self.active is not batch:
            raise ValueError("stale or mismatched cache completion")
        if self._view and batch.phase == "data":
            through = max(self._through[wid] for wid in batch.warps)
            self._view.maintain(through, batch.spaces, batch.acquire)
        for wid in batch.warps:
            if batch.phase == "data" and self._requests[wid].rule.invalidate_fetch:
                self._fetch.add(wid)
            else:
                self._fetch.discard(wid)
                self._done.add(wid)
        self.active = None

    def retire(self, wid: int) -> Fence:
        if type(wid) is not int or wid not in self._done:
            raise ValueError("fence writeback is not ready")
        self._through.pop(wid, None)
        self._done.remove(wid)
        return self._requests.pop(wid)

    def finish(self) -> None:
        if self._requests:
            raise ValueError(f"unfinished fences for warps {sorted(self._requests)}")
