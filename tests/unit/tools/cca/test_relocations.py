"""The immediates a relocated object's instructions carry decode to the value each relocation computes.

Each encoder of ``objects.py`` writes an offset or address into an instruction template; the scalar
decoder of ``riscv.py`` (which the lift executes) must read the same value back, across the range
of each format. Linking real objects is checked in tests/integration/tools/cca/test_objects.py.
"""

import pytest

from tests.assertions import raises

from merlin.tools.cca import objects
from merlin.tools.cca.lifting import LiftError, load_elf
from merlin.tools.cca.riscv import Machine, decode, expand_compressed, sext

RV64 = Machine(64, "byte", 0, "imafdc")
BEQ, JAL, C_BEQZ, C_J = 0x00000063, 0x0000006F, 0xC001, 0xA001  # beq x0, x0; jal x0; c.beqz s0; c.j
LUI, ADDI, SD = 0x000002B7, 0x00028293, 0x00513023  # lui t0; addi t0, t0; sd t0, 0(sp)


@pytest.mark.parametrize("bits, encode, template, compressed", [
    (13, objects._b_type, BEQ, False), (21, objects._j_type, JAL, False),
    (9, objects._cb_type, C_BEQZ, True), (12, objects._cj_type, C_J, True)])
def test_branch_and_jump_offsets_round_trip_through_the_decoder(bits, encode, template, compressed):
    for offset in [-(1 << (bits - 1)), -2, 0, 2, 6, 0x22, (1 << (bits - 1)) - 2, -0x2A]:
        word = encode(template, offset)
        inst = decode(expand_compressed(word, RV64) if compressed else word, RV64)
        assert inst.imm == offset, (hex(word), offset)
        assert word & ~{13: 0xFE000F80, 21: 0xFFFFF000, 9: 0x1C7C, 12: 0x1FFC}[bits] & 0xFFFFFFFF == template


@pytest.mark.parametrize("value", [0, 0x7FF, 0x800, -0x800, -1, 0x12345678, -0x7FFFF800, 0x7FFFF7FF, 0x80000FFC - (1 << 32)])
def test_a_hi20_lo12_pair_rebuilds_the_value(value):
    hi = decode(objects._u_type(LUI, value), RV64).imm
    lo_i = decode(objects._i_type(ADDI, value - (((value + 0x800) >> 12) << 12)), RV64).imm
    lo_s = decode(objects._s_type(SD, value - (((value + 0x800) >> 12) << 12)), RV64).imm
    assert sext(hi + lo_i, 64) == value == sext(hi + lo_s, 64)


def test_a_file_that_is_neither_an_executable_nor_a_risc_v_object_is_refused(tmp_path):
    elf = bytearray(64)
    elf[:6] = b"\x7fELF\x02\x01"
    elf[16:20] = (1).to_bytes(2, "little") + (62).to_bytes(2, "little")  # ET_REL, x86-64
    (tmp_path / "x86.o").write_bytes(bytes(elf))
    with raises(LiftError, contains="machine 62 is not RISC-V"):
        load_elf(tmp_path / "x86.o")
