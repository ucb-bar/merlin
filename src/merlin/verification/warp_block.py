"""Observed warp issue order and fixed-participant blocking barriers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.divergence import Rendezvous
from merlin.contracts.isa.collective import LocalBarrier
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.lane_memory import LaneFence
from merlin.contracts.isa.lane_ops import MaskOp, WarpOp
from merlin.contracts.isa.policy import require_form
from merlin.contracts.model import Design
from merlin.contracts.views import Record

from .lane_registers import LaneRegisters, LaneUpdate
from .visibility import PrivateView, Visibility
from .warp_control import ControlStep, WarpTrace
from .warp_fences import Fence, FenceQueue
from .warp_memory import Access, WarpMemory


@dataclass(frozen=True)
class Arrival:
    index: int
    generation: int
    pending: tuple[str, ...]
    waiting: frozenset[int]
    released: frozenset[int]


@dataclass(frozen=True)
class Spawn:
    entry: int
    children: tuple[int, ...]
    active: int


def _leader(warp: WarpTrace, mode: Record, fields: dict[str, int], field: str) -> int:
    cpu = warp.cpu
    lane = cpu.warp.leader_index(warp.active)
    port, = (p for p in mode["register_operands"] if p["field"] == field)
    if not fields[field] and port["hardwired_zero"]:
        return 0
    values = cpu.registers.get((port["register_file"], fields[field]), ())
    value = values[lane] if len(values) == cpu.warp.width else None
    if type(value) is not int or not 0 <= value < (1 << cpu.xlen):
        raise ValueError(f"missing leader value for {field}")
    return value


class WarpBlock:
    """One barrier namespace. Specify the participants of each collective at launch.

    Only whole, reconverged work masks qualify. A held arrival must retry
    the same instruction. Ready signals are observed inputs to the drain rule.
    A uniform cluster launch numbers warps in core-major order and shares
    one counter and generation for each physical context and slot.
    """

    def __init__(self, design: Design, masks: Sequence[int], *, cluster: System | None = None,
                 visibility: Visibility | None = None):
        self._design = design
        self._memory = WarpMemory(design)
        limits = self._memory.warp.block
        if limits is None:
            raise ValueError("undeclared block limits")
        self.cores: tuple[str, ...] = ("core",)
        self._collective: str | None = None
        if cluster is not None:
            if not cluster.fabric or not cluster.fabric.collective:
                raise ValueError("missing cluster collective profile")
            issuer = cluster.component(cluster.fabric.issuer)
            self._collective = cluster.fabric.collective.instruction
            if not issuer.implements(design):
                raise ValueError("wrong cluster issuer")
            self.cores = tuple(core.name for core in cluster.cores if issuer in core.components)
            if not self.cores or limits.barrier_scope != "cluster":
                raise ValueError("expected cluster-scoped barrier counters")
        self.warps_per_core, tail = divmod(len(masks), len(self.cores))
        if tail:
            raise ValueError("expected a uniform warp count on each core")
        limits.check(self.warps_per_core)
        self.limits = limits
        self.masks = tuple(masks)
        if not all(masks):
            raise ValueError("expected nonempty launch masks")
        self.warps = tuple(WarpTrace(LaneRegisters(design), m) for m in masks)
        self._spawned = False
        self._startup: set[int] = set()
        self._expanded: set[int] = set()
        self._activate = {
            m["id"] for m in self._memory.modes if "mask_control" in m and MaskOp.read(m) == MaskOp.SET
        }
        self._entries: dict[int, int] = {}
        self._allocations: list[set[tuple[int, str, int]]] = [set() for _ in self.cores]
        self._destinations = {
            m["id"]: tuple(p for p in m.get("register_operands", ()) if p["access"] == "write")
            for m in self._memory.modes
        }
        self._slots: dict[tuple[int, int], Rendezvous] = {}
        self._history: dict[tuple[int, int], int] = {}
        self._sources: dict[tuple[int, int], str] = {}
        self._held: dict[int, tuple[int, int, int]] = {}
        self._barriers = {m["id"]: (LocalBarrier.read(m), m) for m in self._memory.modes if "local_barrier" in m}
        self._fences = {m["id"]: LaneFence.read(m) for m in self._memory.modes
                        if "lane_fence" in m and m.get("availability", "available") == "available"}
        self.views: tuple[PrivateView, ...] = ()
        if visibility:
            spaces = {binding.rule.space for binding in self._memory.bindings.values()}
            names = {s.name for s in spaces} | {w.name for s in spaces for w in s.windows if not w.volatile}
            if not visibility.spaces <= names:
                raise ValueError("undeclared private memory space")
            self._memory.data = visibility.data
            self.views = tuple(PrivateView(visibility) for _ in self.cores)
        self.fences = tuple(FenceQueue(core, view=self.views[core] if self.views else None)
                            for core in range(len(self.cores)))

    @property
    def data(self) -> dict[tuple[str, int], int]:
        return self._memory.data

    def bind(self, context: int, slot: int, participants: tuple[int, ...]) -> None:
        if type(context) is not int or not 0 <= context < self.limits.max_warps:
            raise ValueError("invalid context")
        if self._collective and context >= self._barriers[self._collective][0].contexts:
            raise ValueError("context aliases another cluster barrier")
        state = self.limits.barrier(self.warps_per_core, slot, participants, cores=len(self.cores))
        if (context, slot) in self._slots:
            raise ValueError("retire the existing context before reusing its slots")
        if any(other != context and not state.participants.isdisjoint(group.participants)
               for (other, _), group in self._slots.items()):
            raise ValueError("warp already bound to another context")
        state.phase = self._history.get((context, slot), 0)
        self._slots[context, slot] = state

    def retire(self, context: int) -> None:
        keys = [key for key in self._slots if key[0] == context]
        if type(context) is not int or not keys or any(c == context for c, _, _ in self._held.values()):
            raise ValueError("missing context or outstanding arrival")
        for key in keys:
            self._slots[key].finish()
        for key in keys:
            self._history[key] = self._slots.pop(key).phase
            self._sources.pop(key, None)

    @property
    def waiting(self) -> frozenset[int]:
        blocked = frozenset(w for state in self._slots.values() for w in state.waiting)
        return blocked.union(*(q.blocked for q in self.fences))

    def _running(self, wid: int) -> WarpTrace:
        if type(wid) is not int or not 0 <= wid < len(self.warps):
            raise ValueError("unknown warp")
        if any(wid in barrier.waiting for barrier in self._slots.values()):
            raise ValueError("warp is waiting at a barrier")
        if wid in self.fences[wid // self.warps_per_core].blocked:
            raise ValueError("warp has an outstanding fence")
        return self.warps[wid]

    def _check(self, wid: int, context: int, slot: int) -> Rendezvous:
        warp = self._running(wid)
        warp.finish()
        if type(context) is not int or type(slot) is not int:
            raise ValueError("expected integer context and slot")
        state = self._slots.get((context, slot))
        if state is None or wid not in state.participants:
            raise ValueError("unbound barrier or unexpected warp")
        # A lane-zero launch can start full-width work. Each participant must
        # explicitly enable its own lanes, even when their arrivals interleave.
        expected = self.masks[wid]
        if expected == 1 and not self._expanded.isdisjoint(state.participants):
            if wid not in self._expanded:
                raise ValueError("missing full-warp activation before arrival")
            expected = (1 << warp.cpu.warp.width) - 1
        if warp.active != expected:
            raise ValueError("partial launch mask cannot establish full participation")
        return state

    def _bind_masks(self, state: Rendezvous) -> None:
        # Once a group participates at startup width, a peer cannot widen it mid-barrier.
        if self._expanded.isdisjoint(state.participants):
            self._startup.difference_update(state.participants)

    def arrive(self, wid: int, context: int, slot: int, generation: int) -> Arrival:
        """Observe a completed runtime arrival, separate from an encoded synchronization instruction."""
        if wid in self._entries:
            raise ValueError("runtime arrival cannot establish a child entry PC")
        if wid in self._held:
            raise ValueError("outstanding encoded barrier")
        state = self._check(wid, context, slot)
        return self._advance(wid, context, slot, state, generation, "runtime")

    def _advance(self, wid: int, context: int, slot: int, state: Rendezvous, generation: int, source: str) -> Arrival:
        if self._sources.get((context, slot), source) != source:
            raise ValueError("cannot mix runtime and encoded arrivals at a bound slot")
        released = state.arrive(wid, generation)
        self._bind_masks(state)
        self._sources[context, slot] = source
        return Arrival(context * self.limits.barrier_ids + slot, state.phase, (), frozenset(state.waiting),
                       state.participants if released else frozenset())

    def _check_entry(self, wid: int, pc: int | None) -> None:
        if wid in self._entries and (type(pc) is not int or pc != self._entries[wid]):
            raise ValueError("first instruction must issue at the child entry PC")

    def barrier(self, wid: int, word: int, *, ready: Mapping[str, bool], generation: int | None = None,
                pc: int | None = None) -> Arrival:
        warp = self._running(wid)
        if pc is not None:
            warp.check_pc(pc)
        self._check_entry(wid, pc)
        cpu = warp.cpu
        name, fields = decode(cpu.modes, word)
        require_form(cpu.rules, name)
        encode(cpu.modes, name, fields)
        if name not in self._barriers:
            raise ValueError("expected an available local blocking barrier")
        if self._collective and name != self._collective:
            raise ValueError("expected the selected cluster barrier instruction")
        rule, mode = self._barriers[name]
        if mode.get("availability", "available") != "available":
            raise ValueError("unavailable barrier")
        if ready.keys() != set(rule.drains) or any(type(v) is not bool for v in ready.values()):
            raise ValueError("incomplete or unknown barrier drain inputs")
        context, slot = rule.indices(_leader(warp, mode, fields, rule.selector), self.limits, cpu.xlen)
        state = self._check(wid, context, slot)
        if generation is not None and (type(generation) is not int or generation != state.phase):
            raise ValueError("unexpected barrier phase")
        if _leader(warp, mode, fields, rule.count) != len(state.participants):
            raise ValueError("arrival count differs from launch participants")
        request = (context, slot, word)
        if self._held.get(wid, request) != request:
            raise ValueError("changed outstanding arrival")
        pending = tuple(key for key in rule.drains if not ready[key])
        if self._sources.get((context, slot), "encoded") != "encoded":
            raise ValueError("cannot mix runtime and encoded arrivals at a bound slot")
        if pending:
            self._bind_masks(state)
            self._sources[context, slot] = "encoded"
            self._held[wid] = request
            return Arrival(context * self.limits.barrier_ids + slot, state.phase, pending,
                           frozenset(state.waiting), frozenset())
        arrival = self._advance(wid, context, slot, state, state.phase, "encoded")
        self._held.pop(wid, None)
        self._entries.pop(wid, None)
        return arrival

    def spawn(self, word: int) -> Spawn:
        """Observe the first prefix launch from warp zero. No recycling or cluster scheduling."""
        if self._spawned or len(self.warps) != 1 or self._collective or self._slots or self._history:
            raise ValueError("expected an isolated initial warp before barrier binding")
        warp = self._running(0)
        warp.finish()
        cpu = warp.cpu
        name, fields = decode(cpu.modes, word)
        mode, = (m for m in cpu.modes if m["id"] == name)
        require_form(cpu.rules, name)
        if (mode.get("availability", "available") != "available" or "warp_operation" not in mode
                or word != encode(cpu.modes, name, fields)):
            raise ValueError("expected an available canonical warp launch")
        op = WarpOp.read(mode)
        if not op.spawns:
            raise ValueError("expected a warp launch")
        count, entry = (_leader(warp, mode, fields, port["field"]) for port in mode["register_operands"])
        self.limits.check(count)
        if entry % warp.stride:
            raise ValueError("unaligned entry outside fixed-word replay")
        active = 1 if op == WarpOp.SPAWN_FIRST else (1 << cpu.warp.width) - 1
        children = tuple(range(1, count))
        self.warps += tuple(WarpTrace(LaneRegisters(self._design), active) for _ in children)
        self.masks += (active,) * len(children)
        if op == WarpOp.SPAWN_FIRST:
            self._startup = {wid for wid, mask in enumerate(self.masks) if mask == 1}
        self.warps_per_core = count
        self._entries = dict.fromkeys(children, entry)
        self._spawned = True
        return Spawn(entry, children, active)

    def issue(self, wid: int, word: int, pc: int) -> LaneUpdate | ControlStep | tuple[Access, ...] | Fence:
        warp = self._running(wid)
        warp.check_pc(pc)
        if wid in self._held:
            raise ValueError("barrier still draining")
        self._check_entry(wid, pc)
        name, fields = decode(warp.cpu.modes, word)
        assigned = self._allocations[wid // self.warps_per_core]
        new = set()
        if self.limits.rename_slots is not None:
            # This is a lower bound. Earlier assignments outside the observed prefix are unknown.
            for port in self._destinations[name]:
                index = fields[port["field"]]
                if index or not port["hardwired_zero"]:
                    new.add((wid, port["register_file"], index))
            if len(assigned) + len(new - assigned) > self.limits.rename_slots:
                raise ValueError("distinct register destinations exceed the core's rename slots")
        result = self._issue(wid, warp, word, pc, name, fields)
        if wid in self._startup and name in self._activate and warp.active == (1 << warp.cpu.warp.width) - 1:
            self._expanded.add(wid)
        assigned.update(new)
        self._entries.pop(wid, None)
        return result

    def _issue(self, wid: int, warp: WarpTrace, word: int, pc: int, name: str,
               fields: dict[str, int]) -> LaneUpdate | ControlStep | tuple[Access, ...] | Fence:
        if name in self._fences:
            require_form(warp.cpu.rules, name)
            if word != encode(warp.cpu.modes, name, fields) or not warp.active:
                raise ValueError("expected a canonical fence from an active warp")
            request = Fence(wid, pc, name, self._fences[name].resolve(fields))
            self.fences[wid // self.warps_per_core].accept(request)
            return request
        if name in self._memory.bindings:
            if self.views:
                view = self.views[wid // self.warps_per_core]
                return self._memory.transfer(warp.cpu, warp.active, word, view=view)
            if len(self.cores) > 1:
                raise ValueError("cross-core transfers require explicit visibility evidence")
            return self._memory.step(warp, word)
        if name in self._barriers:
            raise ValueError("barrier requires observed drain inputs")
        return warp.issue(word, pc)

    def finish(self) -> None:
        """Check the observed prefix. A launch alone provides no child completion evidence."""
        if self._held:
            raise ValueError("unfinished barrier drain")
        for view in self.views:
            view.finish()
        for queue in self.fences:
            queue.finish()
        for state in self._slots.values():
            state.finish()
        for warp in self.warps:
            warp.finish()
