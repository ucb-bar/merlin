"""Enumerate interleavings of finite, per-warp completion traces.

Each instruction completes as one step. This tests order sensitivity under
sequential consistency. It cannot infer hardware readiness or weak ordering.
"""

from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

from .warp_block import WarpBlock
from .warp_control import ControlStep

Order = tuple[int, ...]


@dataclass(frozen=True)
class Issue:
    word: int
    pc: int
    redirect: int | None = None


@dataclass(frozen=True)
class Barrier:
    word: int
    ready: Mapping[str, bool]


@dataclass
class Orders:
    visited: int = 0
    completed: int = 0
    truncated: bool = False
    witnesses: dict[Hashable, Order] = field(default_factory=dict)
    refusals: dict[str, Order] = field(default_factory=dict)

    @property
    def invariant(self) -> bool:
        return not self.truncated and not self.refusals and len(self.witnesses) == 1


def explore(block: WarpBlock, streams: Sequence[Sequence[Issue | Barrier]],
            observe: Callable[[WarpBlock], Hashable], *, budget: int) -> Orders:
    """Keep one issue order per distinct observation or refusal. Never mutate the input."""
    if type(budget) is not int or budget < 1 or len(streams) != len(block.warps):
        raise ValueError("supply a positive prefix budget and one trace per warp")
    result = Orders()
    initial = (0,) * len(streams)
    stack: list[tuple[WarpBlock, tuple[int, ...], Order]] = [(block, initial, ())]
    while stack:
        state, positions, prefix = stack.pop()
        runnable = [w for w, i in enumerate(positions) if i < len(streams[w]) and w not in state.waiting]
        if not runnable:
            try:
                state.finish()
            except ValueError as error:
                result.refusals.setdefault(str(error), prefix)
                continue
            result.completed += 1
            result.witnesses.setdefault(observe(state), prefix)
        for wid in runnable:
            if result.visited >= budget:
                result.truncated = True
                return result
            result.visited += 1
            order = (*prefix, wid)
            index = positions[wid]
            event = streams[wid][index]
            # Instruction descriptions are immutable during execution. Only fork live state.
            child = deepcopy(state, {id(w.cpu.modes): w.cpu.modes for w in state.warps})
            try:
                if isinstance(event, Barrier):
                    child.barrier(wid, event.word, ready=event.ready)
                else:
                    update = child.issue(wid, event.word, event.pc)
                    redirect = update.redirect if isinstance(update, ControlStep) else None
                    if event.redirect != redirect:
                        raise ValueError("control redirect differs from the supplied trace")
            except ValueError as error:
                result.refusals.setdefault(str(error), order)
                continue
            advanced = (*positions[:wid], index + 1, *positions[wid + 1:])
            stack.append((child, advanced, order))
    return result
