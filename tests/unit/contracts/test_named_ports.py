"""Sequencer input roles are independent of decode order and spelling."""

import pytest

from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    bits,
    sequencer,
    word,
)


class Stream:
    rocc = word(0x0B)
    LEFT = Command(3, rs1=(bits("size", 5, 0),), description="Load width.", rtl="WIDE")
    RIGHT = Command(4, rs1=(bits("size", 5, 0),), description="Load depth.")
    UNUSED = Command(5, SourceRegisters(), description="Ignore.", reserved="Unused")
    GO = Command(6, SourceRegisters(), description="Run.")


def catalog(**ports):
    class Pipeline(InstructionCatalog):
        encoding = Stream()
        scan = sequencer(Stream, launch=Stream.GO, slots=3, **ports)

    return Pipeline()


def test_named_settings_keep_command_identity_and_physical_scope():
    isa = catalog(depth=Stream.RIGHT, width=Stream.LEFT)
    registers = isa.registers("GO")
    assert isa.controllers["GO"]["configured_by"] == ["LEFT", "RIGHT"]
    assert str(registers.depth.size) == "RIGHT.size"
    assert str(registers.width.size) == "WIDE.size"
    with pytest.raises(AttributeError, match="unknown setup port"):
        _ = registers.height
    with pytest.raises(ValueError, match="no such field"):
        _ = registers.depth.count


def test_named_settings_reject_unrelated_or_inactive_commands():
    class Foreign:
        LEFT = Command(3, rs1=(bits("size", 5, 0),), description="Load width.")

    with pytest.raises(ValueError, match="outside"):
        catalog(width=Foreign.LEFT)
    with pytest.raises(ValueError, match="duplicate"):
        catalog(width=Stream.LEFT, depth=Stream.LEFT)
    with pytest.raises(ValueError, match="active setup"):
        catalog(width=Stream.UNUSED)
    with pytest.raises(ValueError, match="active setup"):
        catalog(width=Stream.GO).registers("GO")
