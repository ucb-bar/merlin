"""A two-entry queue, swizzled rows and contended ports outside the bundled designs."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.contracts.authored import load_target
from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.arbitration import arbitrate
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.schedule import (
    Buffer,
    Issue,
    Reservation,
    Resource,
    place,
)
from merlin.contracts.isa.automata import Transition, machine
from merlin.contracts.isa.effect_memory import footprints
from merlin.contracts.isa.effects import _record, footprint
from merlin.contracts.isa.equations import Address, Bytes
from merlin.contracts.isa.indexed import IndexedTransfer
from merlin.contracts.isa.projections import BlockOutputs, LoadPort, RowDMA
from merlin.contracts.isa.transitions import Controllers
from merlin.testgen.qualification.protocols import controllers

v = Symbols()


def compiled(*regions):
    design = SimpleNamespace(software={"configuration": {}}, configuration={}, numerics={"formats": {}})
    layouts = {"send": SimpleNamespace(fields=[], registers={})}
    doc = _record({"send": footprint(*regions)})
    return footprints(doc, layouts, set(layouts), design, names={"count", "base", "mask"})["send"]


def test_non_affine_transfer_against_scalar_walk():
    patch = IndexedTransfer("swizzle", Address(v.base), ((v.y, v.count), (v.x, 8)),
                            Bytes(v.y * 24 + 2 * (v.x ^ (v.y & v.mask))), Bytes(2), where=v.x < v.y)
    access = compiled(patch.record())
    assert access.names == {"base", "count", "mask"}
    for mask in (0, 3, 7):
        report = access.evaluate({"base": 10, "count": 8, "mask": mask}, 255)
        got = {byte for lo, hi in report["ranges"] for byte in range(lo, hi)}
        want = {10 + y * 24 + 2 * (x ^ (y & mask)) + b for y in range(8) for x in range(y) for b in (0, 1)}
        assert got == want
    for env in ({"base": 10, "count": 8}, {"base": 10, "count": 10**10, "mask": 0},
                {"base": 255, "count": 2, "mask": 0}):
        assert "unbounded" in access.evaluate(env, 255)
    with pytest.raises(ValueError, match="fresh"):
        compiled(IndexedTransfer("bad", Address(0), ((v.base, 2),), Bytes(v.base), Bytes(1)).record())
    with pytest.raises(ValueError, match="not a field"):
        compiled(IndexedTransfer("bad", Address(0), ((v.i, 2),), Bytes(v.j), Bytes(1)).record())


def queue_isa():
    def event(name, code):
        return {"id": name, "width": 8, "encoding": "word", "priority": 0, "mask": 3, "match": code,
                "operands": [{"name": "data", "offset": 2, "width": 2}], "operand_domains": []}

    s = v.state
    rule = machine(Transition("PUSH", {"depth": s.depth + 1, "tail": v.data}, when=s.depth < 2),
                   Transition("POP", {"depth": s.depth - 1}, when=s.depth > 0),
                   Transition("RESET", {"depth": 0, "tail": 0}),
                   registers={"depth": (2, 0), "tail": (2, 0)})
    return {"instructions": [event("PUSH", 1), event("POP", 2), event("RESET", 3)],
            "controllers": {"PUSH": rule}}


def test_synthesize_and_replay():
    isa = queue_isa()
    result = controllers(isa, {})["PUSH"]
    assert result["status"] == "checked"
    # 3 occupancy states x 4 tail values x (4 pushes, pop, reset).
    assert len(result["events"]) == 72 and result["refused"] == 20
    for event in result["events"]:
        n = event["before"]["depth"]
        step = event["command"]
        if (step == "PUSH" and n == 2) or (step == "POP" and n == 0):
            assert event["after"] is None
        else:
            assert event["after"]["depth"] == {"PUSH": n + 1, "POP": n - 1, "RESET": 0}[step]
    replay = Controllers(isa)
    assert replay.issue_word(0, 13)["after"] == {"depth": 1, "tail": 3}
    assert replay.issue_word(1, 5)["after"] == {"depth": 2, "tail": 1}
    with pytest.raises(ValueError, match="disabled"):
        replay.issue_word(2, 9)
    assert replay.issue_word(3, 2)["before"] == {"depth": 2, "tail": 1}
    assert replay.issue_word(4, 3)["after"] == {"depth": 0, "tail": 0}
    with pytest.raises(TimeoutError):
        replay.machines["PUSH"].synthesize(budget=3)


def test_machine_refuses_overlap_overflow_and_foreign_fields():
    isa = queue_isa()
    rules = isa["controllers"]["PUSH"]["rules"]
    rules.append(rules[0])
    assert "overlapping" in controllers(isa, {})["PUSH"]["reason"]
    rules.pop()
    rules[0]["updates"]["tail"] = 4
    assert "overflow" in controllers(isa, {})["PUSH"]["reason"]
    rules[0]["updates"]["tail"] = "state.unknown"
    with pytest.raises(ValueError, match="not a field"):
        Controllers(isa)


def test_arbiter_and_stalled_lifetimes():
    units = [Resource("bus"), Resource("compute")]
    a = Issue("a", "bus", 0, 1, 3, uses=("data",))
    b = Issue("b", "bus", 0, 1, 1)
    c = Issue("c", "bus", 0, 1, 1)
    d = Issue("d", "compute", 0, 1, 1, after=("a",), uses=("data",))
    queues = [[a, b], [c], [d]]
    fixed = arbitrate(units, queues, policy="priority")
    assert [(i.name, i.start) for i in fixed.issues] == [("a", 0), ("b", 1), ("c", 2), ("d", 3)]
    run = arbitrate(units, queues, policy="round_robin", blocked={"bus": {0}}, holds={"a": {1, 3}})
    assert [(i.name, i.start) for i in run.issues] == [("a", 1), ("c", 3), ("b", 4), ("d", 6)]
    layout = place({"ram": RowLayout(4)}, units, run.issues, [Buffer("data", "ram", 4)])
    assert layout.lifetimes["data"] == range(1, 7)
    with pytest.raises(TimeoutError):
        arbitrate(units, queues, policy="round_robin", budget=2)
    with pytest.raises(ValueError, match="hold outside"):
        arbitrate(units, queues, policy="priority", holds={"b": {0}})


def test_atomic_grants_and_product_timing():
    # A blocked secondary resource must not reserve the primary.
    uses_both = Issue("both", "a", 0, 1, 2, also=(Reservation("b", 2),))
    run = arbitrate([Resource("a"), Resource("b")], [[uses_both], [Issue("one", "a", 0, 1, 1)]],
                    policy="priority", blocked={"b": {0}})
    assert [op.name for op in run.issues] == ["one", "both"]
    target = load_target(Path("examples/designs/atlas/spec"))
    for unit in target.dot:
        stream = [unit.product_issue(str(i), 0) for i in range(7)]
        issued = arbitrate(target.issue_resources, [stream], policy="priority").issues
        assert [op.start for op in issued] == [32 * i for i in range(7)]
        target.place(issued, ())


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
