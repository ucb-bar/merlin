"""Replay scalable vector words on a sparse register file with live configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from merlin.contracts.hardware.lanes import Activity, ScalableVector, VectorMode
from merlin.contracts.hardware.strips import IllegalMode
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.policy import form_restrictions, require_form
from merlin.contracts.isa.vector_memory import TransferBinding
from merlin.contracts.isa.vector_ops import (
    FloatOp,
    Fold,
    MapLanes,
    SetLength,
    VectorBinding,
    vector_engine,
)
from merlin.contracts.model import Design
from merlin.contracts.numerics.words import Extend, Saturating

from .vector_memory import MemoryWindow, TransferUpdate, transfer

Lanes = tuple[int | None, ...]


@dataclass(frozen=True)
class LengthUpdate:
    instruction: str
    destination: int | None
    mode: VectorMode | None
    encoded: int
    length: int
    allowed: range
    tails: bool
    masked: bool


@dataclass(frozen=True)
class VectorUpdate:
    instruction: str
    mode: VectorMode
    activity: Activity
    sources: tuple[range, ...]
    mask_register: int | None
    destination: range
    before: Lanes
    values: Lanes
    clipped: int
    register_file: str
    exceptions: int = 0

    def accepts(self, observed: Sequence[int]) -> bool:
        """An agnostic integer lane may retain its previous value or become all ones."""
        ones = (1 << self.mode.element_bits) - 1
        return len(observed) == self.activity.width and all(
            type(x) is int and (
                (x == self.before[i] or x == ones) if self.activity.agnostic >> i & 1 else x == self.values[i]
            ) for i, x in enumerate(observed)
        )


@dataclass
class VectorState:
    """Live issue state shared by the vector engine and any register-fed extensions."""

    setting: LengthUpdate | None = None
    start: int = 0
    enabled: bool = True
    scalars: dict[int, int] = field(default_factory=dict)
    xlen: int | None = None

    def configure(self, update: LengthUpdate) -> None:
        self.setting = update
        if update.destination:
            self.scalars[update.destination] = update.length
        self.start = 0


class VectorFile:
    """Views with different element widths and grouping share the same low-to-high bytes."""

    def __init__(self, engine: ScalableVector, register_bits: int, state: VectorState | None = None):
        self.state = state
        self.engine = engine
        self.register_bits = register_bits
        self._bytes: dict[int, int] = {}

    def _start(self, base: int, mode: VectorMode) -> int:
        if mode.engine != self.engine or mode.register_bits != self.register_bits:
            raise ValueError("incompatible vector register geometry")
        return mode.registers(base).start * (self.register_bits // 8)

    def read(self, base: int, mode: VectorMode) -> Lanes:
        offset, size = self._start(base, mode), mode.element_bits // 8
        width = len(mode.registers(base)) * self.register_bits // mode.element_bits
        result: list[int | None] = []
        for start in range(offset, offset + width * size, size):
            try:
                result.append(int.from_bytes(bytes(self._bytes[start + i] for i in range(size)), "little"))
            except KeyError:
                result.append(None)
        return tuple(result)

    def write(self, base: int, mode: VectorMode, values: Sequence[int | None], *, preserve: int = 0) -> None:
        offset, size = self._start(base, mode), mode.element_bits // 8
        width = len(mode.registers(base)) * self.register_bits // mode.element_bits
        if len(values) != width or any(
            x is not None and (type(x) is not int or not 0 <= x < 1 << mode.element_bits) for x in values
        ):
            raise ValueError(f"expected {width} unsigned {mode.element_bits}-bit elements")
        for lane, value in enumerate(values):
            if preserve >> lane & 1:
                continue
            start = offset + lane * size
            if value is None:
                for i in range(size):
                    self._bytes.pop(start + i, None)
            else:
                self._bytes.update(enumerate(value.to_bytes(size, "little"), start))

    def predicate(self, register: int, start: int, length: int) -> int:
        raw = 0
        for lane in range(start, length):
            index = register * (self.register_bits // 8) + lane // 8
            if index not in self._bytes:
                raise ValueError(f"uninitialized mask bit for lane {lane}")
            raw |= (self._bytes[index] >> (lane % 8) & 1) << lane
        return raw


class VectorRegisters:
    """Interpret configuration and arithmetic. No timing or memory subsystem is assumed."""

    def __init__(self, design: Design, *, register_bits: int, scalars: Mapping[int, int] | None = None):
        self.engine = vector_engine(design.software)
        assert self.engine.control is not None
        self.control = self.engine.control
        self.xlen: int = design.isa["xlen"]
        self.register_bits = register_bits
        self.mode(self.control.minimum_bits)  # Check the physical width before accepting any event.
        if register_bits > 65536:
            raise ValueError("register width exceeds vector replay budget")
        self.modes = tuple(design.isa["instructions"])
        self.rules = dict(form_restrictions(design))
        self.bindings = {m["id"]: VectorBinding.read(m) for m in self.modes
                         if "vector_operation" in m and m.get("availability", "available") == "available"}
        self.transfers = {m["id"]: TransferBinding.read(m) for m in self.modes
                          if "vector_transfer" in m and m.get("availability", "available") == "available"}
        self.state = VectorState(scalars=dict(scalars or {}), xlen=self.xlen)
        self.scalars = self.state.scalars
        self.vectors = VectorFile(self.engine, register_bits, self.state)
        self._choices: dict[tuple[int, int], int] = {}
        self.start = 0
        self._saturated = False
        self._pending_clip = False
        self.rounding: int | None = None
        self.exceptions = 0

    @property
    def saturated(self) -> bool:
        """Architectural result at retirement, independently of CSR forwarding."""
        return self._saturated

    def read_saturation(self, *, completed: bool) -> bool:
        """Require completion evidence for a sticky bit that could still change."""
        if type(completed) is not bool:
            raise ValueError("expected a completion observation")
        if self._pending_clip and not completed:
            raise ValueError("saturation is pending vector completion")
        self._pending_clip = False
        return self.saturated

    def clear_saturation(self, *, completed: bool) -> None:
        """Clearing before a pending clip is ordered would make the new value ambiguous."""
        self.read_saturation(completed=completed)
        self._saturated = False

    @property
    def setting(self) -> LengthUpdate | None:
        return self.state.setting

    @property
    def start(self) -> int:
        return self.state.start

    @start.setter
    def start(self, value: int) -> None:
        self.state.start = value

    def mode(self, element_bits: int, group: int | Fraction = 1) -> VectorMode:
        return self.engine.mode(register_bits=self.register_bits, element_bits=element_bits, group=group)

    def step(self, word: int, *, length: int | None = None,
             observed: Sequence[int] | None = None,
             memory: MemoryWindow | None = None) -> LengthUpdate | VectorUpdate | TransferUpdate:
        if self.state.enabled is not True:
            raise ValueError("vector state disabled")
        name, fields = decode(self.modes, word)
        require_form(self.rules, name)
        encode(self.modes, name, fields)
        if name in self.transfers:
            if length is not None or observed is not None or memory is None:
                raise ValueError(f"{name}: supply only the memory window for a transfer")
            return transfer(self, name, fields, self.transfers[name], memory)
        if memory is not None:
            raise ValueError(f"{name}: unexpected memory window")
        if name not in self.bindings:
            raise ValueError(f"{name}: no available vector equation")
        binding = self.bindings[name]
        if isinstance(binding.rule, SetLength):
            if observed is not None:
                raise ValueError("configuration does not write a vector")
            update = self._configure(name, binding, fields, length)
            self.state.configure(update)
            return update
        if length is not None:
            raise ValueError("vector length can be selected only during configuration")
        result = self._apply(name, binding, fields)
        if observed is not None and not result.accepts(observed):
            raise ValueError(f"{name}: observed result violates the active, mask or tail policy")
        self.vectors.write(result.destination.start, result.mode, result.values if observed is None else observed,
                           preserve=result.activity.preserved)
        self.exceptions |= result.exceptions
        if result.clipped:
            self._pending_clip = True
            self._saturated = True
        self.start = 0
        return result

    def scalar(self, name: str, index: int) -> int:
        value = self.scalars.get(index) if index else 0
        if type(value) is not int or not 0 <= value < 1 << self.xlen:
            raise ValueError(f"{name}: missing or invalid scalar register {index}")
        return value

    def _configure(self, name: str, binding: VectorBinding, fields: dict[str, int],
                   selected: int | None) -> LengthUpdate:
        rule, ports = binding.rule, binding.ports
        assert isinstance(rule, SetLength)

        def read(key: str) -> int:
            index = fields[key]
            return self.scalar(name, index) if key in ports.sources else index

        raw, count = read(rule.mode), read(rule.request)
        dest = fields[ports.destination] or None
        use_zero = rule.request in ports.sources and fields[rule.request] == 0
        try:
            bits, group, tails, masked = self.control.decode(raw & ~self.control.alternate_mask)
            if raw & self.control.alternate_mask:
                raise ValueError(f"{name}: alternate format requires an explicit extension")
            mode = self.mode(bits, group)
        except IllegalMode:
            if use_zero and dest is None:
                raise ValueError(f"{name}: cannot preserve length with an illegal mode") from None
            if selected is not None and (type(selected) is not int or selected != 0):
                raise ValueError(f"{name}: illegal mode must clear length") from None
            return LengthUpdate(name, dest, None, 1 << (self.xlen - 1), 0, range(1), False, False)

        if use_zero:
            count = mode.capacity
            if dest is None:
                old = self.setting
                if not old or not old.mode or mode.capacity != old.mode.capacity:
                    raise ValueError(f"{name}: retaining length requires unchanged capacity")
                count = old.length
        allowed = mode.balanced_lengths(count)
        # Multiple lengths are architecturally legal, but one implementation must be deterministic.
        key = count, mode.capacity
        if selected is None:
            selected = self._choices.get(key)
        if selected is None:
            if len(allowed) > 1:
                raise ValueError(f"{name}: supply the selected length in [{allowed.start}, {allowed.stop - 1}]")
            selected = allowed.start
        if type(selected) is not int or selected not in allowed:
            raise ValueError(f"{name}: length outside [{allowed.start}, {allowed.stop - 1}]")
        if len(allowed) > 1 and self._choices.setdefault(key, selected) != selected:
            raise ValueError(f"{name}: inconsistent length for the same request and capacity")
        return LengthUpdate(name, dest, mode, raw, selected, allowed, tails, masked)

    def _fold(self, name: str, binding: VectorBinding, fields: dict[str, int], op: Fold,
              mode: VectorMode, mask: int | None) -> VectorUpdate:
        setting, ports = self.setting, binding.ports
        assert setting is not None
        if self.start:
            raise ValueError(f"{name}: reduction requires zero restart")
        vector, seed = (fields[key] for key in ports.sources)
        scalar = self.mode(mode.element_bits)
        dst = fields[ports.destination]
        before = self.vectors.read(dst, scalar)
        values = list(before)
        predicate = None if mask is None else self.vectors.predicate(mask, 0, setting.length)
        selected = mode.activity(setting.length, predicate=predicate)
        written = scalar.activity(int(setting.length > 0), tail_agnostic=setting.tails)
        lanes = self.vectors.read(vector, mode)
        if setting.length:
            total = self.vectors.read(seed, scalar)[0]
            if total is None:
                raise ValueError(f"{name}: unknown reduction seed")
            for lane in range(setting.length):
                if selected.active >> lane & 1:
                    value = lanes[lane]
                    if value is None:
                        raise ValueError(f"{name}: unknown reduction input")
                    total = op.operation.evaluate(total, value, mode.element_bits)
            values[0] = total
            for i in range(1, len(values)):
                if written.agnostic >> i & 1 and before[i] != (1 << mode.element_bits) - 1:
                    values[i] = None
        return VectorUpdate(name, scalar, written, (mode.registers(vector), scalar.registers(seed)),
                            mask, scalar.registers(dst), before, tuple(values), 0, ports.register_file)

    def _apply(self, name: str, binding: VectorBinding, fields: dict[str, int]) -> VectorUpdate:
        rule, ports, setting = binding.rule, binding.ports, self.setting
        assert isinstance(rule, MapLanes)
        if not setting or not setting.mode:
            raise ValueError(f"{name}: missing or illegal vector configuration")
        if type(self.start) is not int or not 0 <= self.start < self.register_bits:
            raise ValueError(f"{name}: invalid restart index")
        if self.start and not self.control.restart:
            raise ValueError(f"{name}: nonzero arithmetic restart index is unsupported")
        mode, op = setting.mode, rule.operation
        if isinstance(op, Fold):
            mask = None if fields[rule.bypass] else self.control.mask_register
            return self._fold(name, binding, fields, op, mode, mask)
        if isinstance(op, FloatOp) and (mode.element_bits not in (32, 64)
                                       or type(self.rounding) is not int or self.rounding not in range(5)):
            raise ValueError(f"{name}: expected binary32/64 and a live rounding mode")
        source = mode
        if isinstance(op, Extend):
            source = self.mode(mode.element_bits // op.factor, mode.group / op.factor)
        destination = mode.registers(fields[ports.destination])
        groups = tuple(source.registers(fields[k]) for k in ports.sources)
        if isinstance(op, Extend):
            group, = groups
            if (set(group).intersection(destination)
                    and (source.group < 1 or group.stop != destination.stop)):
                raise ValueError(f"{name}: widening requires a whole source group at the high end of the destination")
        mask = None if fields[rule.bypass] else self.control.mask_register
        if mask in destination:
            raise ValueError(f"{name}: masked destination overlaps its predicate register")
        predicate = None if mask is None else self.vectors.predicate(mask, self.start, setting.length)
        activity = mode.activity(setting.length, start=self.start, predicate=predicate,
                                 mask_agnostic=setting.masked, tail_agnostic=setting.tails)
        inputs = [self.vectors.read(group.start, source) for group in groups]
        before = self.vectors.read(destination.start, mode)
        values = list(before)
        clipped = exceptions = 0
        for i in range(activity.width):
            # The next instruction may depend only on values common to both permitted outcomes.
            if activity.agnostic >> i & 1 and before[i] != (1 << mode.element_bits) - 1:
                values[i] = None
            if not activity.active >> i & 1:
                continue
            args = [column[i] for column in inputs]
            data = [x for x in args if x is not None]
            if len(args) != len(data):
                raise ValueError(f"{name}: uninitialized or agnostic input at active lane {i}")
            if isinstance(op, FloatOp):
                from merlin.tools.cca.fp import binary_status

                assert self.rounding is not None
                values[i], raised = binary_status(op.value, int(mode.element_bits == 64), data[0], data[1], self.rounding)
                exceptions |= raised
            elif isinstance(op, Extend):
                values[i] = op.evaluate(data[0], mode.element_bits)
            elif isinstance(op, Saturating):
                values[i], event = op.evaluate(data[0], data[1], mode.element_bits)
                clipped |= int(event) << i
            else:
                values[i] = op.evaluate(data[0], data[1], mode.element_bits)
        return VectorUpdate(name, mode, activity, groups, mask, destination, before, tuple(values), clipped,
                            ports.register_file, exceptions)
