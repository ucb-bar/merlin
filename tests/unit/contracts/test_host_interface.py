"""Small independent controller examples with deliberately nonconsecutive banks."""

from dataclasses import replace

import pytest

from merlin.contracts.controllers import (
    Bytes,
    Controls,
    HostInterface,
    ProductStages,
    Retained,
    RowBuffer,
    Rows,
)
from merlin.contracts.formulas import Formula
from merlin.contracts.isa.host_interface import table_conditions, table_fields
from merlin.contracts.isa.operands import Value, update_only
from merlin.contracts.isa.projections import LoadPort
from merlin.contracts.isa.rocc import (
    Command,
    Form,
    Instruction,
    InstructionCatalog,
    SourceRegisters,
    limit,
    packed,
    word,
)
from merlin.contracts.isa.rocc_binding import Fields


def test_retained_configuration_rebinds_with_its_encoding() -> None:
    class Layout:
        rocc = word(0x0B)
        SET = Command(0, rtl="SEL")
        START = Command(1, SourceRegisters())
        DOT = Command(2, SourceRegisters())
        AGAIN = Command(3, SourceRegisters())
        CLEAR = Command(4, SourceRegisters())
        WAIT = Command(5, SourceRegisters())

    isa = InstructionCatalog(encoding=Layout())
    ops = isa.family(Layout.rocc)
    for cmd in (Layout.START, Layout.DOT, Layout.AGAIN, Layout.CLEAR, Layout.WAIT):
        ops(cmd, "Test stage")
    layout = limit(
        packed(offset=1, keep=1, size=2, output=2, mode=1, stride=3, zero=2, even=2), "size", minimum=2, maximum=2
    )
    layout = limit(limit(layout, "mode", minimum=1), "stride", step=2)
    layout = limit(layout, "zero", maximum=0)
    layout = limit(layout, "even", minimum=1, step=2)
    bank = SourceRegisters.selected(packed(kind=1)[0], 0, rs1=layout, rs2=None)

    @ops.forms(Layout.SET)(bank)
    def mode(keep: Value, stride: Value):
        "Change output or update only the stride."
        if keep:
            update_only(stride)

    state = Retained.from_catalog(isa, "SET", "mode")
    assert state == Retained("SEL", "mode", bank, preserve_when="keep")
    with pytest.raises(ValueError, match="retained setting"):
        replace(state, preserve_when="mode").full_update(isa)
    interface = HostInterface(
        stages=ProductStages("START", "DOT", "AGAIN"),
        buffer=RowBuffer("local", "sram", Rows(32), Bytes(4)),
        address_limit=Formula.constant(256),
        configuration=state.writes("output", stride=4),
        controls=Controls(reset=isa["CLEAR"], wait=isa["WAIT"]),
        loads=(),
        stores=(),
    )
    first = interface.bind(isa)
    second = interface.bind(isa)
    assert first.commands is not second.commands
    assert first.commands.operations == second.commands.operations
    assert first.commands.operations["SEL"]["forms"]["mode"]["requires"] == {
        "mode.stride": [4],
        "mode.keep": [0],
        "mode.size": [2],
        "mode.mode": [1],
        "mode.zero": [0],
        "mode.even": [2],
    }
    for invalid in ({"size": 3}, {"stride": 3}, {"stride": 8}):
        with pytest.raises(ValueError, match="unsupported value"):
            replace(interface, configuration=state.writes("output", **invalid)).bind(isa)
    with pytest.raises(ValueError, match="update predicate"):
        state.writes("output", keep=1)
    with pytest.raises(ValueError, match="source field"):
        state.writes("typo")


def test_load_pitch_ignores_unrelated_retained_operands() -> None:
    class Layout:
        rocc = word(0x0B)

    isa = InstructionCatalog(encoding=Layout())
    fields = SourceRegisters(rs1=packed(slot=2, pitch=6, gain=1))
    config = Form("setup", "test", fields, {"bank": "slot"})
    host = {"memory": "host", "stride": ["last", "setup", 3, "pitch"]}
    rules = [{"reads": [host, ["last", "setup", 1, "gain"]]}]
    read = Form("fetch", "test", SourceRegisters(), {"cases": rules})
    isa.instructions.extend(
        [Instruction("SET", Layout.rocc, 0, [config]), Instruction("FETCH", Layout.rocc, 1, [read])]
    )
    port = LoadPort.resolve(isa, "FETCH")
    assert str(port.pitch) == "SET.setup.slot3.pitch"
    assert str(port.fields.gain) == "SET.setup.slot3.gain"
    host["stride"] = ["last", "setup", 4, "pitch"]
    with pytest.raises(ValueError, match="context index"):
        LoadPort.resolve(isa, "FETCH")


def test_table_consumers_must_agree_on_packing_and_state() -> None:
    fields = Fields(SourceRegisters(rs1=packed(base=8, count=3, size=3, partial=1)))
    address = ["last", "dictionary", 3]
    table = {
        "base": [*address, "base"],
        "count": [*address, "count"],
        "bits": [*address, "size"],
        "entries": 8,
        "entry_width": 5,
    }
    assert table_fields([table], "dictionary", 8) == ("base", "count", "size", 5)
    with pytest.raises(ValueError, match="one table layout"):
        table_fields([table, dict(table, entry_width=4)], "dictionary", 8)
    with pytest.raises(ValueError, match="inconsistent table"):
        table_fields([dict(table, count=["last", "dictionary", 2, "count"])], "dictionary", 8)
    terms = [[["this", "partial"], False], [["==", ["this", "size"], 5], True]]
    assert list(map(str, table_conditions(terms, fields, "size", 5))) == ["size == 5", "not partial"]
    bounds = [
        [["this", "count"], True],
        [["==", ["low", ["this", "base"], 2], 0], True],
        [["<=", ["+", ["this", "base"], ["*", ["this", "count"], 5]], 256], True],
    ]
    guards = table_conditions([*terms, *bounds], fields, "size", 5, count="count")
    assert set(map(str, guards)) == {"size == 5", "not partial", "count > 0", "base % 4 == 0", "base + count * 5 <= 256"}
    with pytest.raises(ValueError, match="predicate"):
        table_conditions(terms, fields, "size", 4)
    with pytest.raises(ValueError, match="predicate"):
        table_conditions([*terms, [["this", "partial"], True]], fields, "size", 5)
