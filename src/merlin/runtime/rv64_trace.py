"""Observe command operands in a straight-line RV64 function using its pointer ABI."""

import struct
from dataclasses import dataclass
from pathlib import Path

from merlin.tools.cca.objects import load_object


@dataclass(frozen=True)
class Pointer:
    argument: int


@dataclass(frozen=True)
class Command:
    word: int
    lhs: int | Pointer
    rhs: int | Pointer


FENCE = 0x0FF0000F
REGISTER_FIELDS = (31 << 15) | (31 << 20)
_MASK = (1 << 64) - 1
_VOLATILE = {0, 5, 6, 7, *range(10, 18), *range(28, 32)}


def _signed(value, bits):
    return (value ^ (1 << (bits - 1))) - (1 << (bits - 1))


def trace_words(code, parameters, *, is_command):
    """Track ABI pointers and constants through a deliberately small RV64 subset.

    Calls, branches, memory operations, compressed instructions and unknown register
    reads are refused. A pointer remains symbolic, independent of its runtime address.
    """
    if not 0 <= parameters <= 8 or not code or len(code) % 4:
        raise ValueError("expected a nonempty 32-bit instruction stream and up to eight ABI arguments")
    registers = [None] * 32
    registers[0] = 0
    registers[10:10 + parameters] = map(Pointer, range(parameters))
    commands = []

    def read(index):
        value = registers[index]
        if value is None:
            raise ValueError(f"unknown RV64 register x{index}")
        return value

    for offset in range(0, len(code), 4):
        word = int.from_bytes(code[offset:offset + 4], "little")
        if word == 0x00008067:
            if offset + 4 == len(code):
                return commands
            raise ValueError("RV64 return precedes the end of the certified function")
        if word == FENCE:
            commands.append(None)
            continue
        opcode, rd, funct3 = word & 127, word >> 7 & 31, word >> 12 & 7
        rs1, rs2 = word >> 15 & 31, word >> 20 & 31
        if is_command(word):
            commands.append(Command(word & ~REGISTER_FIELDS, read(rs1), read(rs2)))
            continue
        if rd not in _VOLATILE:
            raise ValueError(f"RV64 writes protected ABI register x{rd}")
        immediate = _signed(word >> 20, 12)
        if opcode == 0x37:  # LUI
            value = _signed(word & 0xFFFFF000, 32)
        elif opcode in (0x13, 0x1B) and funct3 == 0:  # ADDI, ADDIW
            base = read(rs1)
            if isinstance(base, Pointer):
                if immediate or opcode != 0x13:
                    raise ValueError("only direct forwarding of DMA ABI pointers is supported")
                value = base
            else:
                value = base + immediate
                if opcode == 0x1B:
                    value = _signed(value & 0xFFFFFFFF, 32)
        elif opcode == 0x13 and funct3 == 1 and word >> 26 == 0:  # SLLI
            base = read(rs1)
            if not isinstance(base, int):
                raise ValueError("RV64 shift would change a DMA ABI pointer")
            value = base << (word >> 20 & 63)
        else:
            raise ValueError(f"unsupported RV64 instruction {word:#010x} at byte {offset}")
        if rd:
            registers[rd] = value & _MASK if isinstance(value, int) else value
    raise ValueError("RV64 function has no return")


def trace_object(path, parameters, *, is_command):
    """Read the actual executable section and refuse relocations that may rewrite it."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01" or data[16:18] != b"\x01\0":
        raise ValueError("expected a relocatable little-endian RV64 object")
    try:
        program = load_object(path, data, allow_executable_relocations=False)
    except (struct.error, IndexError) as error:
        raise ValueError("invalid RV64 object structure") from error
    if program.externals or len(program.code) != 1:
        raise ValueError("expected one self-contained RV64 executable section")
    start, end = program.code[0]
    if program.symbols.get("forward") != start:
        raise ValueError("forward must start the certified section")
    code, = (body for base, body, _ in program.segments if base == start and len(body) == end - start)
    return trace_words(code, parameters, is_command=is_command)
