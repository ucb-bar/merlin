import struct

import pytest

from merlin.tools.cca import fp
from merlin.tools.cca.riscv import Machine, State, decode, execute, expand_compressed

RV64 = Machine(64, "byte", 0, "imafdc")

# (compressed, expanded) encodings from llvm-mc for rv64 +c / -c.
COMPRESSED = [(0x4515, 0x00500513), (0x1141, 0xFF010113), (0x8082, 0x00008067), (0xE406, 0x00113423),
              (0x60A2, 0x00813083), (0x6508, 0x00853503), (0xC501, 0x00050463), (0xBFF5, 0xFFDFF06F),
              (0x2505, 0x0015051B), (0x6585, 0x000015B7)]


@pytest.mark.parametrize("half,full", COMPRESSED)
def test_compressed_expansion_matches_the_assembler(half, full):
    assert expand_compressed(half, RV64) == full


def run(words, machine=RV64, regs=None):
    state = State(machine, regs=[0] + [None] * 31, reg_ids=[0] * 32)
    for r, v in (regs or {}).items():
        state.set_reg(r, v, state.new_write(0, (), v, "given"))
    pc, steps = 0, []
    for word in words:
        steps.append(execute(state, pc, decode(word, machine)))
        pc += 4
    return state, steps


def test_alu_values_and_provenance():
    # lui a1, 1; addi a1, a1, 16; slli a1, a1, 4
    state, _ = run([0x000015B7, 0x01058593, 0x00459593])
    assert state.regs[11] == 0x10100
    chain = [state.log[state.reg_ids[11]]]
    while chain[-1].sources:
        chain.append(state.log[chain[-1].sources[0]])
    assert [w.pc for w in chain] == [8, 4, 0]


def test_unknown_values_propagate_and_branches_report_them():
    # add a0, a1, a2 with a1 unknown; beq a0, zero, 8
    state, steps = run([0x00C58533, 0x00050463], regs={12: 1})
    assert state.regs[10] is None and steps[1].unknown_branch


def test_word_addressed_branch_offsets_are_halved():
    word_machine = Machine(32, "word", 1, "")
    state = State(word_machine, regs=[0] * 32, reg_ids=[0] * 32)
    step = execute(state, 10, decode(0x00000463, word_machine))  # beq x0, x0, +8 bytes = 4 words
    assert step.taken and step.next_pc == 14


def test_memory_keeps_the_stored_value_and_its_origin():
    # addi a0, zero, 77; sd a0, 0(sp); ld a1, 0(sp)
    state, _ = run([0x04D00513, 0x00A13023, 0x00013583], regs={2: 0x1000})
    assert state.regs[11] == 77
    load = state.log[state.reg_ids[11]]
    store = state.log[load.sources[0]]
    assert store.note == "store" and state.log[store.sources[0]].pc == 0


def bits32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def test_float_rounding_modes_and_conversions():
    third = fp.arith("div", 0, bits32(1.0), bits32(3.0), fp.RNE)
    assert third == bits32(1.0 / 3.0)
    assert fp.arith("div", 0, bits32(1.0), bits32(3.0), fp.RTZ) == third - 1  # 1/3 rounds up to nearest
    assert fp.to_int(0, bits32(-2.5), True, 32, fp.RNE) == -2
    assert fp.to_int(0, bits32(-2.5), True, 32, fp.RMM) == -3
    assert fp.to_int(0, bits32(float("nan")), True, 32, fp.RTZ) == 2**31 - 1
    assert fp.from_int(0, 16777217, fp.RNE) == bits32(16777216.0)
    assert fp.arith("sub", 1, 0x3FF0000000000000, 0x3FF0000000000000, fp.RDN) == 1 << 63  # -0 when rounding down


def csr(f3, rd, rs1, number):
    return (number << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x73


def test_storage_csrs_read_back_and_other_csrs_are_unknown():
    machine = Machine(32, "word", 1, "", reset_zero=True, csr_storage=((0xC10, 0xC11),))
    state = State(machine, regs=[0] * 32, reg_ids=[0] * 32)
    for pc, word in enumerate([
        0x04200093,             # addi x1, x0, 0x42
        csr(1, 0, 1, 0xC11),    # csrrw x0, 0xC11, x1
        0x00F00193,             # addi x3, x0, 15
        csr(3, 2, 3, 0xC11),    # csrrc x2, 0xC11, x3   old 0x42 -> x2; 0xC11 = 0x40
        csr(2, 4, 0, 0xC11),    # csrrs x4, 0xC11, x0   read back 0x40
        csr(2, 5, 0, 0xC00),    # csrrs x5, 0xC00, x0   cycle counter
        csr(6, 6, 0, 0xC10),    # csrrsi x6, 0xC10, 0   untouched storage CSR at reset
    ]):
        execute(state, pc, decode(word, machine))
    assert (state.regs[2], state.regs[4], state.regs[5], state.regs[6]) == (0x42, 0x40, None, 0)


def test_forgotten_memory_reads_unknown_except_kept_ranges_and_later_writes():
    image = [(0x1000, bytearray(range(32)), "data"), (0x2000, bytearray(b"\x13\x00\x00\x00"), "code")]
    state = State(RV64, image=image)
    state.store(0x1004, 1, 0xAB, state.new_write(0, (), 0xAB, "store"))
    wrote = state.new_write(8, (), None, "accelerator wrote memory")
    state.forget_bytes([(0x1000, 0x1002)], wrote)
    assert state.load(0x1000, 2) == (None, {wrote}) and state.load(0x1004, 1)[0] == 0xAB
    lost = state.new_write(12, (), None, "accelerator may have written any memory")
    state.memory.forget([(0x2000, 0x2004)], lost)
    assert state.load(0x1004, 1) == (None, {lost}) and state.load(0x3000, 1) == (None, {lost})
    assert state.load(0x2000, 4)[0] == 0x13  # kept: the code
    state.store(0x1010, 1, 7, state.new_write(16, (), 7, "store"))
    assert state.load(0x1010, 1)[0] == 7


@pytest.mark.parametrize("a,b,q,r", [
    (2**63 - 1, 3, 3074457345618258602, 1),
    (1 - 2**63, 3, -3074457345618258602, -1),
    (2**63 - 1, -3, -3074457345618258602, 1),
    (-2**63, -1, -2**63, 0),
    (-19, 0, -1, -19),
])
def test_signed_division_keeps_all_integer_bits(a, b, q, r):
    # div x3, x1, x2 and rem x4, x1, x2
    state, _ = run([0x0220C1B3, 0x0220E233], regs={1: a, 2: b})
    assert state.regs[3:5] == [q & RV64.mask, r & RV64.mask]
