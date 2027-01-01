"""Check observed mask-control instructions and their effects on intervening arithmetic."""

from dataclasses import dataclass

from merlin.contracts.hardware.divergence import MaskTrace
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.lane_ops import MaskOp, WarpOp, displacement
from merlin.contracts.isa.policy import require_form
from merlin.contracts.views import Record

from .lane_registers import LaneRegisters, LaneUpdate, Values


@dataclass(frozen=True)
class ControlStep:
    instruction: str
    before: int
    after: int
    redirect: int | None = None
    marker: int | None = None


@dataclass(frozen=True)
class _Frame:
    marker: int
    resume: int
    register_token: bool


class WarpTrace:
    """One warp in program order. A split saves the address following its instruction."""

    def __init__(self, registers: LaneRegisters, active: int):
        if registers.warp.width > registers.xlen:
            raise ValueError("active mask wider than a control register")
        widths = {mode["width"] for mode in registers.modes}
        if len(widths) != 1 or (bits := widths.pop()) % 8:
            raise ValueError("expected one byte-aligned instruction width")
        self.stride = bits // 8
        self.cpu = registers
        self.trace = MaskTrace(registers.warp, active)
        self._frames: list[_Frame] = []
        self._controls: dict[str, tuple[MaskOp | WarpOp, Record]] = {}
        for mode in registers.modes:
            if "mask_control" in mode:
                self._controls[mode["id"]] = MaskOp.read(mode), mode
            if "warp_operation" in mode:
                self._controls[mode["id"]] = WarpOp.read(mode), mode

    @property
    def active(self) -> int:
        return self.trace.active

    def check_pc(self, pc: int) -> None:
        if type(pc) is not int or not 0 <= pc < 1 << self.cpu.xlen:
            raise ValueError("expected a byte address")
        if pc % self.stride:
            raise ValueError("unaligned instruction address outside fixed-word replay")

    def issue(self, word: int, pc: int) -> LaneUpdate | ControlStep:
        if not self.active:
            raise ValueError("no active threads")
        self.check_pc(pc)
        name, fields = decode(self.cpu.modes, word)
        if name not in self._controls:
            return self.cpu.step(word, self.active)
        require_form(self.cpu.rules, name)
        encode(self.cpu.modes, name, fields)
        action, mode = self._controls[name]
        ports = mode.get("register_operands", ())
        reads = [p for p in ports if p["access"] == "read"]
        writes = [p for p in ports if p["access"] == "write"]
        before = self.active
        warp = self.cpu.warp

        def vector(port: Record) -> Values:
            index = fields[port["field"]]
            if port["hardwired_zero"] and index == 0:
                return (0,) * warp.width
            result = self.cpu.registers.get((port["register_file"], index), (None,) * warp.width)
            if len(result) != warp.width:
                raise ValueError("control operand width differs from the warp width")
            return result

        def source(port: Record, lane: int) -> int:
            value = vector(port)[lane]
            if type(value) is not int or not 0 <= value < 1 << self.cpu.xlen:
                raise ValueError(f"{name}: missing or invalid control operand for lane {lane}")
            return value

        def leader(port: Record) -> int:
            return source(port, warp.leader_index(before))

        marker = redirect = None
        if isinstance(action, WarpOp):
            bits = self.cpu.xlen
            result = before
            if action.spawns:
                raise ValueError("warp launch requires a block with observed initial occupancy")
            if action == WarpOp.PC_RELATIVE:
                result = (pc + displacement(mode, fields)) % (1 << bits)
            elif action != WarpOp.ACTIVE:
                base = leader(reads[0]) if action == WarpOp.INDIRECT else pc
                taken = True
                if action.conditional:
                    # Require both operands in every participating lane, even after a true vote.
                    lanes = warp.branch_lanes(before)
                    votes = tuple(action.taken(source(reads[0], i), source(reads[1], i), bits) for i in lanes)
                    taken = any(votes)
                if taken:
                    redirect = (base + displacement(mode, fields)) % (1 << bits)
                    if redirect % self.stride:
                        raise ValueError(f"{name}: unaligned control target is outside the fixed-word replay")
                result = (pc + self.stride) % (1 << bits)
            if writes:
                port, = writes
                index = fields[port["field"]]
                if index or not port["hardwired_zero"]:
                    self.cpu.registers[port["register_file"], index] = tuple(
                        result if before >> i & 1 else old for i, old in enumerate(vector(port))
                    )
        elif action == MaskOp.JOIN:
            if not self._frames:
                raise ValueError("unmatched join")
            frame = self._frames[-1]
            if bool(reads) != frame.register_token:
                raise ValueError("inconsistent split and join token ports")
            token = leader(reads[0]) if reads else frame.marker
            if self.trace.join(token):
                self._frames.pop()
            else:
                redirect = frame.resume
        elif action == MaskOp.SET:
            if self._frames:
                raise ValueError("mask replacement inside a structured split is not modeled")
            self.trace.active = leader(reads[0]) & ((1 << warp.width) - 1)
        else:
            values = tuple(source(reads[0], i) if before >> i & 1 else 0 for i in range(warp.width))
            selected = warp.predicate(before, values, invert=action.inverted)
            if action in (MaskOp.FILTER, MaskOp.FILTER_NOT):
                if self._frames:
                    raise ValueError("predicate filtering inside a structured split is not modeled")
                if not selected:
                    selected = warp.predicate(before, values, invert=action.inverted, fallback=leader(reads[1]))
                self.trace.active = selected
            else:
                prior = vector(writes[0]) if writes else ()
                saved = self.trace.split(selected)
                resume = (pc + self.stride) & ((1 << self.cpu.xlen) - 1)
                self._frames.append(_Frame(saved, resume, bool(writes)))
                if writes:
                    marker = saved
                    port, = writes
                    index = fields[port["field"]]
                    if not port["hardwired_zero"] or index:
                        self.cpu.registers[port["register_file"], index] = tuple(
                            saved if before >> i & 1 else value for i, value in enumerate(prior)
                        )
        return ControlStep(name, before, self.active, redirect, marker)

    def finish(self) -> None:
        self.trace.finish()
