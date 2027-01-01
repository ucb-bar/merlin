"""Replay an ordinary vector transfer into a bounded, byte-addressed memory window."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from merlin.contracts.hardware.lanes import Activity, VectorMode
from merlin.contracts.isa.vector_memory import TransferBinding

if TYPE_CHECKING:
    from .vector_registers import VectorRegisters


@dataclass
class MemoryWindow:
    base: int
    data: bytearray
    uncertain: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        if type(self.base) is not int or self.base < 0 or not isinstance(self.data, bytearray):
            raise ValueError("expected a nonnegative base and mutable byte buffer")

    def read(self, address: int, size: int) -> bytes:
        offset = address - self.base
        if offset < 0 or size < 0 or offset + size > len(self.data):
            raise ValueError("outside memory window")
        if not self.uncertain.isdisjoint(range(address, address + size)):
            raise ValueError("unknown bytes after a partially faulting segment")
        return bytes(self.data[offset:offset + size])


@dataclass(frozen=True)
class VectorFault:
    kind: Literal["alignment", "access"]
    lane: int
    segment: int
    address: int


@dataclass(frozen=True)
class Access:
    lane: int
    segment: int
    address: int
    size: int
    value: int


@dataclass(frozen=True)
class TransferUpdate:
    """Locations describe the completed logical elements, independent of bus transaction order."""

    instruction: str
    store: bool
    mode: VectorMode
    groups: tuple[range, ...]
    activity: Activity
    accesses: tuple[Access, ...]
    fault: VectorFault | None


def transfer(cpu: VectorRegisters, name: str, fields: dict[str, int], binding: TransferBinding,
             memory: MemoryWindow) -> TransferUpdate:
    setting = cpu.setting
    if not setting or not setting.mode:
        raise ValueError(f"{name}: missing or illegal vector configuration")
    if type(cpu.start) is not int or not 0 <= cpu.start < cpu.register_bits:
        raise ValueError(f"{name}: invalid memory restart index")
    rule = binding.rule
    if cpu.start and not rule.restart:
        raise ValueError(f"{name}: memory restart is unsupported")
    mode = setting.mode
    encoded = cpu.mode(rule.element_bits, mode.group * rule.element_bits / mode.element_bits)
    data = mode if rule.ordered_index else encoded
    segments = fields[rule.segments_minus_one] + 1
    span = data.group.numerator
    first = fields[binding.registers]
    if span * segments > rule.max_registers:
        raise ValueError(f"{name}: segment groups exceed the register transfer limit")
    groups = tuple(data.registers(first + i * span) for i in range(segments))
    offsets = None
    if rule.ordered_index:
        start = fields[rule.ordered_index]
        indices = encoded.registers(start)
        if not binding.store and any(set(group).intersection(indices) for group in groups):
            raise ValueError(f"{name}: indexed load destination overlaps the offset group")
        offsets = cpu.vectors.read(start, encoded)
    predicate = None
    if not fields[rule.bypass]:
        mask = cpu.control.mask_register
        if any(mask in group for group in groups):
            raise ValueError(f"{name}: overlapping mask and transfer register views are unsupported")
        predicate = cpu.vectors.predicate(mask, cpu.start, setting.length)
    activity = data.activity(setting.length, start=cpu.start, predicate=predicate,
                             mask_agnostic=setting.masked and not binding.store,
                             tail_agnostic=setting.tails and not binding.store)
    if memory.base + len(memory.data) > 1 << cpu.xlen:
        raise ValueError("memory window exceeds the address space")
    size = data.element_bits // 8
    base = cpu.scalar(name, fields[binding.base]) if activity.active else 0
    stride = cpu.scalar(name, fields[rule.byte_stride]) if rule.byte_stride and activity.active else segments * size
    written: set[int] = set()
    lanes = [list(cpu.vectors.read(g.start, data)) for g in groups]
    completed: list[Access] = []
    fault = None
    for lane in range(cpu.start, setting.length):
        if not activity.active >> lane & 1:
            continue
        offset = offsets[lane] if offsets is not None else lane * stride
        if offset is None:
            raise ValueError(f"{name}: unknown offset at active lane {lane}")
        record = []
        for j in range(segments):
            address = (base + offset + j * size) % (1 << cpu.xlen)
            if address % (size if offsets is not None else rule.alignment):
                fault = VectorFault("alignment", lane, j, address)
                break
            if address < memory.base or address + size > memory.base + len(memory.data):
                fault = VectorFault("access", lane, j, address)
                break
            if binding.store and rule.byte_stride:
                # Strided lanes have no defined last writer. Check active bytes after XLEN wrap.
                span_bytes = range(address, address + size)
                if not written.isdisjoint(span_bytes):
                    raise ValueError(f"{name}: overlapping strided stores have no defined order")
                written.update(span_bytes)
            value = lanes[j][lane] if binding.store else int.from_bytes(memory.read(address, size), rule.byteorder)
            if value is None:
                raise ValueError(f"{name}: unknown store data at lane {lane}, segment {j}")
            record.append(Access(lane, j, address, size, value))
        if fault:
            # Earlier fields of this record can be visible. Do not guess which ones completed.
            for access in record:
                if binding.store:
                    memory.uncertain.update(range(access.address, access.address + size))
                else:
                    lanes[access.segment][lane] = None
            break
        completed.extend(record)

    # No partially interpreted program can modify state on a validation error.
    for access in completed:
        if binding.store:
            address = access.address
            offset = address - memory.base
            memory.data[offset:offset + size] = access.value.to_bytes(size, rule.byteorder)
            memory.uncertain.difference_update(range(address, address + size))
        else:
            lanes[access.segment][access.lane] = access.value
    if not binding.store:
        preserve = activity.preserved
        if fault:
            preserve |= ((1 << activity.width) - 1) ^ ((1 << (fault.lane + 1)) - 1)
        for group, values in zip(groups, lanes, strict=True):
            for i in range(activity.width):
                if activity.agnostic >> i & 1 and values[i] != (1 << data.element_bits) - 1:
                    values[i] = None
            cpu.vectors.write(group.start, data, values, preserve=preserve)
    cpu.start = fault.lane if fault else 0
    return TransferUpdate(name, binding.store, data, groups, activity, tuple(completed), fault)
