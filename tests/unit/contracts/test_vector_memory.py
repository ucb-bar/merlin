"""Field groups, inactive addresses, restart and observable memory effects."""

from fractions import Fraction

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.verification.vector_memory import MemoryWindow, VectorFault
from merlin.verification.vector_registers import VectorRegisters


@pytest.fixture
def cpu():
    device = VectorRegisters(load_design("examples/designs/rvv/spec"), register_bits=256)
    device.step(encode(device.modes, "VSETIVLI", {"rd": 5, "avl": 4, "vtype": 16}))
    return device


def word(cpu, store, *, bits=32, fields=1, masked=False, reg=8):
    ports = {"vs3" if store else "vd": reg, "rs1": 6, "nf": fields - 1, "vm": int(not masked)}
    return encode(cpu.modes, f"VSE{bits}" if store else f"VLE{bits}", ports)


@pytest.mark.parametrize("store", [False, True])
def test_precise_fault_prefix_and_restart(cpu, store):
    mode = cpu.mode(32)
    cpu.vectors.write(8, mode, list(range(100, 108)))
    cpu.scalars[6] = 0x1000
    memory = MemoryWindow(0x1000, bytearray(range(8)))
    op = word(cpu, store)
    row = cpu.step(op, memory=memory)
    assert row.fault == VectorFault("access", 2, 0, 0x1008) and cpu.start == 2
    assert [a.address for a in row.accesses] == [0x1000, 0x1004]
    assert cpu.vectors.read(8, mode)[2:] == tuple(range(102, 108))
    if store:
        assert memory.data.hex() == "6400000065000000"
    else:
        assert cpu.vectors.read(8, mode)[:2] == (0x03020100, 0x07060504)
    memory.data.extend(bytes(range(8, 16)))
    memory.data[0] = 0xEE
    retry = cpu.step(op, memory=memory)
    assert not retry.fault and cpu.start == 0
    assert [a.lane for a in retry.accesses] == [2, 3]
    assert memory.data[0] == 0xEE
    if store:
        assert memory.data[8:].hex() == "6600000067000000"
    else:
        assert cpu.vectors.read(8, mode)[:4] == (0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C)


@pytest.mark.parametrize("store", [False, True])
def test_fault_inside_a_segment_is_not_a_complete_record(cpu, store):
    for i in (8, 9):
        cpu.vectors.write(i, cpu.mode(32), [i] * 8)
    memory = MemoryWindow(0x2000, bytearray(range(12)))
    cpu.scalars[6] = memory.base
    op = word(cpu, store, fields=2)
    row = cpu.step(op, memory=memory)
    assert row.fault == VectorFault("access", 1, 1, 0x200C)
    assert cpu.start == 1
    assert [(a.lane, a.segment) for a in row.accesses] == [(0, 0), (0, 1)]
    if store:
        with pytest.raises(ValueError, match="unknown bytes"):
            memory.read(0x2008, 4)
    else:
        assert cpu.vectors.read(8, cpu.mode(32))[1] is None
    memory.data.extend(bytes(range(12, 32)))
    assert not cpu.step(op, memory=memory).fault
    assert not memory.uncertain
    assert cpu.vectors.read(8, cpu.mode(32))[1] is not None


@pytest.mark.parametrize("store", [False, True])
def test_inactive_addresses_never_fault(cpu, store):
    cpu.vectors.write(0, cpu.mode(8), [0] * 32)
    cpu.scalars[6] = 1
    memory = MemoryWindow(0x1000, bytearray(64))
    row = cpu.step(word(cpu, store, masked=True), memory=memory)
    assert not row.fault and not row.accesses
    assert cpu.step(word(cpu, store), memory=memory).fault == VectorFault("alignment", 0, 0, 1)
    cpu.scalars[6] = 0
    assert cpu.step(word(cpu, store), memory=memory).fault == VectorFault("access", 0, 0, 0)
    cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 0, "vtype": 16}))
    del cpu.scalars[6]
    assert not cpu.step(word(cpu, store), memory=memory).fault


@pytest.mark.parametrize("store", [False, True])
def test_effective_group_legality_and_mask_exclusion(cpu, store):
    cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 0, "vtype": 0}))
    memory = MemoryWindow(0, bytearray())
    for invalid, error in (
        ({"reg": 9, "bits": 16}, "misaligned"),
        ({"reg": 31, "fields": 2, "bits": 8}, "out-of-range"),
        ({"reg": 0, "masked": True}, "overlapping mask"),
        ({"fields": 5, "bits": 16}, "transfer limit"),
    ):
        with pytest.raises(ValueError, match=error):
            cpu.step(word(cpu, store, **invalid), memory=memory)
    cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 1, "vtype": 1}))
    with pytest.raises(ValueError, match="group"):
        cpu.step(word(cpu, store, bits=64), memory=memory)


def test_two_way_segmented_copy_preserves_all_guard_bytes(cpu):
    # SEW=32 and EEW=16 imply half-register fields even when the control says m1.
    mode = cpu.mode(16, Fraction(1, 2))
    for i in (30, 31):
        cpu.vectors.write(i, mode, [i] * 16)
    cpu.vectors.write(0, cpu.mode(8), [5] * 32)
    cpu.scalars[6] = 2
    memory = MemoryWindow(0, bytearray(range(20)))
    load = word(cpu, False, bits=16, fields=2, reg=30, masked=True)
    row = cpu.step(load, memory=memory)
    assert row.groups == (range(30, 31), range(31, 32))
    assert [a.address for a in row.accesses] == [2, 4, 10, 12]
    assert cpu.vectors.read(30, mode) == (0x0302, 30, 0x0B0A) + (30,) * 13
    assert cpu.vectors.read(31, mode) == (0x0504, 31, 0x0D0C) + (31,) * 13
    output = MemoryWindow(0, bytearray([0xBB] * 20))
    cpu.step(word(cpu, True, bits=16, fields=2, reg=30, masked=True), memory=output)
    assert output.data.hex() == "bbbb02030405bbbbbbbb0a0b0c0dbbbbbbbbbbbb"


def test_strided_records_resume_backwards_and_refuse_ambiguous_stores(cpu):
    window = MemoryWindow(0, bytearray(range(48)))
    fields = {"rs1": 6, "rs2": 7, "nf": 1, "vm": 1}
    cpu.scalars.update({6: 36, 7: (1 << cpu.xlen) - 12})
    cpu.start = 1
    load = encode(cpu.modes, "VLSE32", {"vd": 8, **fields})
    row = cpu.step(load, memory=window)
    assert [a.address for a in row.accesses] == [24, 28, 12, 16, 0, 4]
    assert cpu.vectors.read(9, cpu.mode(32))[:4] == (None, 0x1F1E1D1C, 0x13121110, 0x07060504)
    cpu.scalars[7] = 0
    cpu.step(load, memory=window)
    assert cpu.vectors.read(8, cpu.mode(32))[:4] == (0x27262524,) * 4
    with pytest.raises(ValueError, match="overlapping strided stores"):
        cpu.step(encode(cpu.modes, "VSSE32", {"vs3": 8, **fields}), memory=window)
    assert window.data == bytearray(range(48))
