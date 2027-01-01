"""Functional replay of completed lane accesses in an observed order.

Address selection runs the command footprint equations. There is no assumption
that program order across warps establishes visibility, or that a fence has drained.
"""

from dataclasses import dataclass

from merlin.contracts.hardware.lanes import Activity
from merlin.contracts.hardware.mailbox import Mailbox
from merlin.contracts.isa.command_binding import _spec_layout
from merlin.contracts.isa.effect_memory import footprints
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.lane_memory import AccessBinding
from merlin.contracts.isa.policy import form_restrictions, require_form
from merlin.contracts.model import Design
from merlin.contracts.views import Record

from .lane_registers import LaneRegisters, warp_of
from .visibility import PrivateView
from .warp_control import WarpTrace


@dataclass(frozen=True)
class Access:
    lane: int
    space: str
    address: int
    size: int
    value: int
    write: bool


class WarpMemory:
    """One physical byte store per named space shared by the supplied warp traces."""

    def __init__(self, design: Design, *, mailbox: Mailbox | None = None):
        self.data: dict[tuple[str, int], int] = {}
        self.warp = warp_of(design)
        self.modes = tuple(design.isa["instructions"])
        self.rules = dict(form_restrictions(design))
        self.xlen: int = design.isa["xlen"]
        self.bindings: dict[str, AccessBinding] = {}
        layouts = {}
        recipes: Record = {}
        for mode in self.modes:
            if "lane_transfer" not in mode or mode.get("availability", "available") != "available":
                continue
            name = mode["id"]
            access = self.bindings[name] = AccessBinding.read(mode)
            if access.rule.space.bits != self.xlen:
                raise ValueError("address width differs from XLEN")
            layouts[name] = _spec_layout(mode, access.bank)
            page = mailbox.page if mailbox and name in (mailbox.load, mailbox.store) else None
            recipes[name] = access.footprint(page=page)
        self.effects = footprints(recipes, layouts, set(layouts), design)

    def step(self, warp: WarpTrace, word: int) -> tuple[Access, ...]:
        return self.transfer(warp.cpu, warp.active, word)

    def transfer(self, cpu: LaneRegisters, active: int, word: int, *,
                 view: PrivateView | None = None) -> tuple[Access, ...]:
        """A straight-line access does not require a divergence stack."""
        Activity(self.warp.width, active)
        if (cpu.warp != self.warp or cpu.modes != self.modes or cpu.rules != self.rules or cpu.xlen != self.xlen
                or not active):
            raise ValueError("expected an active warp from the bound machine")
        name, fields = decode(self.modes, word)
        require_form(self.rules, name)
        encode(self.modes, name, fields)
        if name not in self.bindings:
            raise ValueError(f"{name}: no available lane transfer")
        binding = self.bindings[name]
        rule = binding.rule
        space, size = rule.space, rule.size
        write = rule.direction == "store"
        mask = (1 << self.xlen) - 1

        def values(key: str) -> list[int | None]:
            index = fields[key]
            if not index and binding.zero:
                return [0] * self.warp.width
            row = cpu.registers.get((binding.bank, index), (None,) * self.warp.width)
            if len(row) != self.warp.width:
                raise ValueError(f"{name}: register width differs from warp")
            return list(row)

        def source(v: int | None) -> int:
            if type(v) is not int or not 0 <= v <= mask:
                raise ValueError(f"{name}: missing or invalid operand in lane {lane}")
            return v

        bases, payload = values(space.base), values(binding.data)
        pending: dict[tuple[str, int], int] = {}
        if view and view.backing.data is not self.data:
            raise ValueError("private view belongs to a different memory")
        visible = view.visible if view else self.data
        lanes = []
        accesses = []
        for lane in range(self.warp.width):
            if not active >> lane & 1:
                continue
            env = {**fields, space.base: source(bases[lane])}
            result = self.effects[name].evaluate(env, mask)
            if "unbounded" in result:
                raise ValueError(f"{name}: unaligned or unsupported address in lane {lane} ({result['unbounded']})")
            region, = result["regions"]
            bank, address = region["name"], region["address"]
            keys = [(bank, address + i) for i in range(size)]
            if write:
                value = source(payload[lane]) & ((1 << (8 * size)) - 1)
                if any(k in pending for k in keys):
                    raise ValueError(f"{name}: conflicting stores at {bank} {address:#x}")
                raw = value.to_bytes(size, space.byteorder)
                pending.update(zip(keys, raw, strict=True))
            else:
                if any(k not in visible for k in keys):
                    raise ValueError(f"{name}: uninitialized read at {bank} {address:#x} in lane {lane}")
                if any(type(visible[k]) is not int or not 0 <= visible[k] <= 255 for k in keys):
                    raise ValueError(f"{name}: expected byte values in {bank} at {address:#x}")
                raw = bytes(visible[k] for k in keys)
                value = int.from_bytes(raw, space.byteorder, signed=rule.signed) & mask
                payload[lane] = value
            if view:
                lanes.append((bank, address, raw))
            accesses.append(Access(lane, bank, address, size, value, write))

        # A bad later lane cannot publish a partial store or clobber an earlier destination.
        if view:
            view.access(lanes, write=write)
        elif write:
            self.data.update(pending)
        if not write and (fields[binding.data] or not binding.zero):
            cpu.registers[binding.bank, fields[binding.data]] = tuple(payload)
        return tuple(accesses)
