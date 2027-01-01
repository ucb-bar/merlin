"""Contended ports, paired beats and block outputs outside the bundled designs."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.contracts.authored import load_target
from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.schedule import (
    Buffer,
    Issue,
    Reservation,
    Resource,
    place,
)
from merlin.contracts.isa.effect_memory import footprints
from merlin.contracts.isa.effects import _record, footprint
from merlin.contracts.isa.equations import Address, Bytes
from merlin.contracts.isa.projections import BlockOutputs, LoadPort, RowDMA

v = Symbols()


def compiled(*regions):
    design = SimpleNamespace(software={"configuration": {}}, configuration={}, numerics={"formats": {}})
    layouts = {"send": SimpleNamespace(fields=[], registers={})}
    doc = _record({"send": footprint(*regions)})
    return footprints(doc, layouts, set(layouts), design, names={"count", "base", "mask"})["send"]


def test_shared_port_and_buffer_lifetimes():
    units = [Resource("bus"), Resource("compute")]
    a = Issue("a", "bus", 0, 1, 3, uses=("data",))
    b = Issue("b", "bus", 1, 1, 2)
    d = Issue("d", "compute", 3, 1, 4, after=("a",), uses=("data",))
    layout = place({"ram": RowLayout(4)}, units, [a, b, d], [Buffer("data", "ram", 4)])
    assert layout.lifetimes["data"] == range(4)
    with pytest.raises(ValueError, match="bus is busy"):
        place({"ram": RowLayout(4)}, units, [a, replace(b, start=0)], [Buffer("data", "ram", 4)])
    with pytest.raises(ValueError, match="no preceding completion"):
        place({"ram": RowLayout(4)}, units, [a, replace(d, start=2)], [Buffer("data", "ram", 4)])


def test_secondary_reservation_and_product_spacing():
    units = [Resource("a"), Resource("b")]
    both = Issue("both", "a", 0, 1, 2, also=(Reservation("b", 2),))
    place({}, units, [both, Issue("one", "a", 1, 1, 2)], ())
    with pytest.raises(ValueError, match="b is busy"):
        place({}, units, [both, Issue("one", "b", 1, 1, 2)], ())
    target = load_target(Path("examples/designs/atlas/spec"))
    for unit in target.dot:
        target.place([unit.product_issue(str(i), 32 * i) for i in range(7)], ())
        with pytest.raises(ValueError, match="busy"):
            target.place([unit.product_issue(str(i), 31 * i) for i in range(2)], ())


def test_bank_order_is_independent_of_decoder_priority():
    from examples.designs.mx_gemmini.spec.isa import MxGemminiISA

    isa = MxGemminiISA()
    ports = LoadPort.banks(isa, "MVIN2")
    assert [(p.bank, p.command) for p in ports] == [(0, "LOAD_CMD"), (1, "LOAD2_CMD"), (2, "LOAD3_CMD")]
    isa.instructions[isa.instructions.index(isa["MVIN"])] = replace(isa["MVIN"])
    with pytest.raises(ValueError, match="declared load bank"):
        LoadPort.banks(isa, "MVIN2")


def test_case_drift_refused():
    from examples.designs.mx_gemmini.spec.isa import MxGemminiISA
    from merlin.contracts.isa.operands import own

    isa = MxGemminiISA()
    incoming = isa["MVIN"]
    case = incoming.active_form.cases[-1]
    case.writes[-1] = case.writes[-1]._replace(destination=replace(case.writes[-1].destination, rows=own.other))
    with pytest.raises(ValueError, match="inconsistent"):
        RowDMA.derive(incoming, direction="load", memory="scratchpad", setting=("load", 0),
                      port=LoadPort.banks(isa, "MVIN")[0].fields)
    outputs = isa["SPAD_REQUANT"]
    layout = outputs.active_form.cases[-1].block_layout
    layout["limit"] += 1
    with pytest.raises(ValueError, match="inconsistent"):
        BlockOutputs.from_command(outputs, elements=layout["elements"])


def test_sequencer_policy_and_reuse(monkeypatch):
    from merlin.contracts.isa.policy import EXCLUDE_HW_CTRL, control_summary
    from merlin.contracts.isa.rocc import (
        Command,
        InstructionCatalog,
        SourceRegisters,
        family,
        word,
    )

    class Encoding:
        rocc = word(0x2B, xlen=32)

        class Scan:
            WINDOW = Command.pair(1, "first", "last")
            UNUSED = Command(2, SourceRegisters(), description="Unused", reserved="Future mode")
            GO = Command(3, SourceRegisters(), description="Start a scan")

    group = Encoding.Scan

    class Catalog(InstructionCatalog, encoding=Encoding):
        @family
        def scan(self, layout):
            self.sequencer(layout.Scan, launch=group.GO, slots=2, fields_only=True, clear=((group.WINDOW, ("first",)),))

    catalog = Catalog()
    loop = catalog.sequencers["GO"]
    ports = loop.launch_inputs({}, {"extent": catalog["WINDOW"]})
    assert dict(ports)["extent"].instruction.name == "WINDOW"
    with pytest.raises(ValueError, match="no settings"):
        loop.launch_inputs({}, {"extent": catalog["UNUSED"]})
    with pytest.raises(ValueError, match="catalog"):
        loop.launch_inputs({}, {"extent": Catalog()["WINDOW"]})
    with pytest.raises(ValueError, match="separate"):
        loop.launch_inputs({"extent": catalog["WINDOW"]}, {"extent": catalog["WINDOW"]})
    with pytest.raises(ValueError, match="external"):
        loop.launch_inputs({"size": catalog["WINDOW"]}, {})
    design = SimpleNamespace(isa={"instructions": catalog.build(), "controllers": catalog.controllers})
    monkeypatch.delenv(EXCLUDE_HW_CTRL, raising=False)
    report = control_summary(design)
    assert report["controllers"]["GO"] == {"kind": "launch", "slots": 2, "configured_by": ["WINDOW"],
                                               "resets": {"WINDOW": 0, "WINDOW.first": 0}}
    assert report["availability_limits"]["UNUSED"]["availability"] == "reserved"
    assert not report["excluded_by_policy"]
    monkeypatch.setenv(EXCLUDE_HW_CTRL, "1")
    assert set(control_summary(design)["excluded_by_policy"]) == {"WINDOW", "UNUSED", "GO"}

    class Other:
        GO = Command(3, SourceRegisters(), description="Different launch")

    def invalid(op, clear):
        class Invalid(InstructionCatalog, encoding=Encoding):
            @family
            def scan(self, layout):
                self.sequencer(layout.Scan, launch=op, slots=2, fields_only=True, clear=clear)
        return Invalid()

    for op, clear, error in [(Other.GO, (), "own family"), (group.UNUSED, (), "active launch"),
                             (group.GO, ((group.WINDOW, ("missing",)),), "invalid reset fields")]:
        with pytest.raises(ValueError, match=error):
            invalid(op, clear).build()


def test_controller_port_names_and_protocol_drift(monkeypatch):
    from merlin.contracts.assembly import Assembly
    from merlin.contracts.authored import _call_bundled
    from merlin.contracts.isa.equations import LoopInputs

    ports = LoopInputs(shape={"count": v.n}, addresses={"source": v.inp}, strides={"pitch": v.step})
    assert tuple(ports.addresses) == ("source",)
    assert list(ports.values) == ["count", "source", "pitch"]
    with pytest.raises(ValueError, match="two port groups"):
        LoopInputs(shape={"n": v.n}, strides={"n": v.step})
    spec = Path("examples/designs/gemmini/spec")
    original = Assembly.command_binding

    def drift(assembly):
        binding = original(assembly)
        binding["hardware_loops"]["LOOP_WS"]["slots"] = slots
        return binding

    monkeypatch.setattr(Assembly, "command_binding", drift)
    slots = 3
    with pytest.raises(ValueError, match="equally sized partitions"):
        _call_bundled(spec, "check_equations")
    # Four partitions fit the physical rows but disagree with the ISA.
    slots = 4
    with pytest.raises(ValueError, match="controller disagree"):
        _call_bundled(spec, "check_equations")


def test_sw_axes_lower_inside_out():
    from merlin.contracts.formulas import positive_counts, within
    from merlin.contracts.isa.equations import strided

    walk = strided("plane", v.base, width=Bytes(2), shape=(2, 3, 4),
                   pitches=(Bytes(64), Bytes(16), Bytes(3)))
    assert walk["rows"] == 4 and walk["row_stride"] == 3 and walk["repeat"] == [[3, 16], [2, 64]]
    observed = compiled(walk).evaluate({"base": 8}, 255)
    expected = [8 + plane * 64 + row * 16 + col * 3 for plane in range(2) for row in range(3) for col in range(4)]
    assert observed["ranges"] == [[n, n + 2] for n in expected]
    with pytest.raises(ValueError, match="one byte pitch"):
        strided("missing", v.base, width=Bytes(2), shape=(2,), pitches=())
    with pytest.raises(ValueError, match="bound"):
        within((v.m, v.n), (v.limit,))
    with pytest.raises(ValueError, match="width"):
        positive_counts(0, v.extent)


def test_port_projection_requires_known_storage_and_selectors():
    from merlin.contracts.isa.ports import HostPort
    from merlin.contracts.isa.rv32 import RV32I, Instruction, RegisterBankEncoding
    from merlin.contracts.isa.word_stream import RegisterSpace, register_effects

    bank = RegisterBankEncoding("reg", "dst")
    dst = bank.write(11, 7)
    op = Instruction("FILL", "Set a register.", RV32I.custom(0x0B, function=(31, 29)), (dst,), {"lane": 2})
    registers = (RegisterSpace(bank, "buffer_{lane}", 3),)
    assert register_effects([op], ["FILL"], registers=registers)["FILL"]["register_files"]["reg"] == {
        "memory": "buffer_2", "rows": "3",
    }
    assert not register_effects([op], ["FILL"], registers=registers, partial=["FILL"])
    with pytest.raises(ValueError, match="unmapped"):
        register_effects([op], ["FILL"], registers=())
    with pytest.raises(ValueError, match="selector"):
        register_effects([replace(op, selectors={})], ["FILL"], registers=registers)
    with pytest.raises(ValueError, match="distinct"):
        HostPort(port="port", base=16, extensions="i", logging=("done",), exits=("done",))


def test_encoded_flag_order_and_mask_share_one_definition():
    from merlin.contracts.isa.effect_expression import Expr
    from merlin.contracts.isa.fields import Flags, bits

    control = Flags(bits("mode", 10, 8), ("start", "hold", "end"))
    flags = control.decode(prefix="is_")
    value = control.mask("end", "start")
    assert value == 5
    assert [Expr(str(flag), {"mode"})({"mode": value}) for flag in flags.values()] == [1, 0, 1]
    with pytest.raises(ValueError, match="unknown flag"):
        control.mask("stop")
    with pytest.raises(ValueError, match="every flag"):
        Flags(bits("mode", 2, 0), ("start", "end"))


def test_split_rows_only_issue_the_odd_tail_on_the_first_beat():
    from merlin.contracts.isa.equations import PairedRows, Rows

    port = PairedRows(split=v.mask, width=Bytes(2), pitch=Bytes(8), offset=Bytes(4),
                      second_when=v.count > 1)
    bursts = compiled(*port.pair("pixels", Address(v.base), v.count))
    for length in (1, 2, 5, 6):
        for split in (0, 1):
            report = bursts.evaluate({"base": 0, "count": length, "mask": split}, 255)
            got = {byte for lo, hi in report["ranges"] for byte in range(lo, hi)}
            rows = length if split or length == 1 else length * 2
            assert got == {4 * i + b for i in range(rows) for b in (0, 1)}
    with pytest.raises(ValueError, match="outer axes"):
        port.pair("pixels", Address(v.base), v.count, repeat=((Rows(2), Bytes(16)),), second_repeat=())


def test_scaled_exit_refuses_an_ambiguous_binding():
    unit = load_target(Path("examples/designs/gemmini/spec")).dot[0]
    with pytest.raises(ValueError, match="full-width"):
        unit.scaled_readout(full="no_flag", bias=unit.readout, setting=unit.readout,
                            scale="scale", relu="relu", columns=1)
    with pytest.raises(ValueError, match="one bias control"):
        unit.scaled_readout(full="source_read_full", bias=unit.readout, setting=unit.readout,
                            scale="scale", relu="relu", columns=1)


def test_block_scale_footprint_preserves_the_typed_ports():
    block = BlockOutputs(v.input, v.codes, v.scale, v.height, v.width, 8, 4, 64)
    result = block.byte_scales(v.group, alignment=4, partial_bytes=Bytes(v.bound))
    exact, partial = result["regions"]
    assert str(exact["address"]) == "scale"
    assert str(exact["row_stride"]) == "height"
    assert str(exact["rows"]) == "width // group"
    assert str(partial["row_bytes"]) == "bound"
    with pytest.raises(ValueError, match="alignment"):
        block.byte_scales(v.group, alignment=0, partial_bytes=Bytes(4))
