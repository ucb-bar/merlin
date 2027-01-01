"""Sequencer input roles are independent of decode order and spelling."""

import pytest

from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    bits,
    family,
    word,
)


def catalog(*, left="width", right="depth", unused=None, launch=None, foreign=None):
    class Stream:
        rocc = word(0x0B)
        LEFT = Command(3, rs1=(bits("size", 5, 0),), description="Load width.", rtl="WIDE", port=left)
        RIGHT = Command(4, rs1=(bits("size", 5, 0),), description="Load depth.", port=right)
        UNUSED = Command(5, SourceRegisters(), description="Ignore.", reserved="Unused", port=unused)
        GO = Command(6, SourceRegisters(), description="Run.", port=launch)

    class Pipeline(InstructionCatalog, encoding=Stream):
        @family
        def scan(self, layout):
            loop = self.sequencer(type(layout), launch=layout.GO, slots=3, fields_only=True)
            if foreign is not None:
                loop.latch(foreign)

    return Pipeline()


def test_named_settings_keep_command_identity_and_physical_scope():
    isa = catalog()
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
        LEFT = Command(3, rs1=(bits("size", 5, 0),), description="Load width.", port="width")

    with pytest.raises(ValueError, match="outside"):
        catalog(left=None, foreign=Foreign.LEFT)
    with pytest.raises(ValueError, match="duplicate"):
        catalog(right="width")
    with pytest.raises(ValueError, match="active setup"):
        catalog(unused="size")
    with pytest.raises(ValueError, match="active setup"):
        catalog(launch="size").registers("GO")
