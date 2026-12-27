"""A small independent data mover with banked host pitches and gaps between encoded fields."""

from dataclasses import replace

import pytest

from merlin.contracts.isa.encoding import decode_payload
from merlin.contracts.isa.operands import Tile, last, write_outputs
from merlin.contracts.isa.rocc import Command, InstructionCatalog, bits, whole, word
from merlin.contracts.model import Design
from merlin.contracts.numerics.arithmetic import signed
from merlin.oot import spec_test
from merlin.testgen.qualification import streams
from merlin.verification.command_stream import Unset


def mover(*, split=False, mixed=False):
    layout = (bits("place", 9, 0), bits("height", 17, 12), bits("width", 25, 20))

    class Encoding:
        PITCH = Command(7, rs1=(bits("channel", 0),), rs2=whole("stride"))
        FETCH = Command(9, rs1=whole("address"), rs2=layout)
        SEND = Command(3, rs1=whole("address"), rs2=layout)

    isa = InstructionCatalog()
    command = isa.family(word(0x2B, xlen=32))

    @command(Encoding.PITCH, bank="channel")
    def pitch():
        "Set the pitch of one channel."

    @command(Encoding.FETCH)
    def fetch(address, place, height, width):
        "Fill a rectangle."
        Tile("local", place, height, width)[:] = Tile("host", address, stride=last.pitch[0].stride)

    @command(Encoding.SEND)
    def send(address, place, height, width):
        "Write a rectangle."
        Tile("host", address, stride=last.pitch[1].stride)[:] = Tile("local", place, height, width)

    if split:
        class Pair:
            SPLIT = Command(11, rs1=(bits("src", 9, 0), bits("left", 19, 10)), rs2=whole("right"))

        @command(Pair.SPLIT)
        def split_copy(src, left, right):
            "Return two tiles simultaneously."
            source = Tile("local", src, 1, 2)
            second = Tile("host", right, 1, 2, stride=2, format="byte") if mixed else Tile("local", right, 1, 2)
            write_outputs((Tile("local", left, 1, 2), source), (second, source))

    def view(key, **values):
        return dict(schema="merlin.design." + key, target="parcel", unresolved=[], **values)

    limits = dict(max_row_bytes=8, size_multiple=1, address_multiple=1)
    memory = dict(bytes=8192, banks=1, row_elements=8, format="byte", address_unit=dict(kind="local_row", bytes=8))
    return Design(
        view("sw", configuration={"width": 8}, memories={"local": memory}, address_spaces={},
             programming={}, transfers={"copy": dict(load=limits, store=limits)}, mappings={}),
        view("nums", formats={"byte": signed(8)}, functions={}, reductions={}, policy={}),
        view("isa", xlen=32, instructions=isa.build()), view("app", matmuls=[], workloads=[], acceptance={}), {})


def test_command_scope_and_bank_overwrites(tmp_path):
    design = mover()
    result = streams.generate(design, tmp_path / "run")
    assert result["predictions"] == {"complete": 2}
    assert result["execution"] == {"unmeasured": 2}
    assert result["settings"]["PITCH.pitch"]["reads"] == 2
    for row in result["cases"]:
        witness = row["attempts"][row["selected"]]["witness"]
        assert witness["expected"] != witness["without_step"]
    program = spec_test.generator(design, 0).case("FETCH.fetch")
    fetch = program.steps[program.target_step][-1]
    prefix = [("PITCH.pitch", {"channel": bank, "stride": stride}) for bank, stride in [(0, 9), (0, 12), (1, 5)]]
    changed = replace(program, steps=[prefix, [fetch]], target_step=1)
    name, index, reads = streams.trace(design, changed)
    assert (name, index) == ("FETCH.fetch", 0)
    assert reads == [{"setting": ["pitch", 0], "field": "stride", "value": 12, "writer": [0, 1],
                      "writer_form": "PITCH.pitch"}]
    with pytest.raises(Unset):
        streams.trace(design, replace(changed, steps=[prefix[2:], [fetch]]))


def test_named_payload_is_invariant_to_padding():
    design = mover()
    fields = dict(address=40, place=4, height=2, width=3)
    canonical, clean = spec_test.words(design.isa, "FETCH.fetch", fields, perturb_unused=False)
    noisy, stress = spec_test.words(design.isa, "FETCH.fetch", fields)
    assert canonical == noisy and stress != clean
    mode = design.isa["instructions"][1]
    for data in (clean, stress):
        name, found = decode_payload(mode, dict(zip(("rs1", "rs2"), data, strict=True)))
        assert name == "fetch" and {**found["rs1"], **found["rs2"]} == fields


def test_control_cannot_receive_credit_for_unchanged_or_unknown_bytes():
    design = mover()
    generator = spec_test.generator(design, 1)
    program = generator.case("FETCH.fetch")
    control = generator.predict(program.steps[:program.target_step] + program.steps[program.target_step + 1:])
    assert streams._observe(generator, replace(program, expected=control))["distinguishing_bytes"] == 0
    unknown = streams._observe(generator, replace(program, expected=dict.fromkeys(program.expected)))
    assert unknown["predicted_bytes"] == unknown["distinguishing_bytes"] == 0


def test_missing_mover_retains_all_obligations(tmp_path):
    design = mover()
    design.software["transfers"].clear()
    report = streams.generate(design, tmp_path / "missing")
    assert report["predictions"] == {"blocked": 2}
    assert all("data mover" in row["reason"] for row in report["cases"])
    assert not report["settings"]["PITCH.pitch"]["reads"]


def test_two_outputs_are_observable_and_overlaps_are_rejected(tmp_path):
    from merlin.verification.command_stream import Machine, Refuted

    design = mover(split=True)
    design.validate()
    key = "SPLIT.split_copy"
    machine = Machine(design)
    machine.memory["local", 1, 0] = ("constant", 11)
    fields = dict(src=1, left=2, right=3)
    assert [p.first for p in machine.touch(key, fields).writes] == [2, 3]
    machine.issue(0, key, fields)
    assert machine.memory["local", 2, 0] == machine.memory["local", 3, 0] == ("constant", 11)
    with pytest.raises(Refuted, match="overlap"):
        machine.issue(1, key, dict(src=1, left=5, right=5))
    assert ("local", 5, 0) not in machine.memory
    report = streams.generate(design, tmp_path / "split")
    row = next(row for row in report["cases"] if row["form"] == key)
    assert row["prediction"] == "complete"
    assert row["attempts"][row["selected"]]["distinguishing_bytes"] == 4


def test_parallel_reads_snapshot_even_when_an_input_is_also_a_destination():
    from merlin.verification.command_stream import Machine

    design = mover(split=True)
    mode = next(m for m in design.isa["instructions"] if m["id"] == "SPLIT")
    case, = mode["payloads"][0]["cases"]
    # First output overwrites the source of the second.
    case["reads"][1]["at"] = ["this", "left"]
    design.validate()
    machine = Machine(design)
    machine.memory["local", 1, 0] = ("constant", 11)
    machine.memory["local", 2, 0] = ("constant", 22)
    machine.issue(0, "SPLIT.split_copy", dict(src=1, left=2, right=3))
    assert machine.memory["local", 2, 0] == ("constant", 11)
    assert machine.memory["local", 3, 0] == ("constant", 22)


def test_mixed_result_on_independent_mover(tmp_path):
    design = mover(split=True, mixed=True)
    design.validate()
    report = streams.generate(design, tmp_path / "mixed")
    row = next(row for row in report["cases"] if row["form"] == "SPLIT.split_copy")
    assert row["prediction"] == "complete", row
    attempt = row["attempts"][row["selected"]]
    assert [r["distinguishing_bytes"] for r in attempt["outputs"]] == [2, 2]


def test_invisible_second_readback_blocks_credit():
    design = mover(split=True)
    gen = spec_test.generator(design, 0)
    case = gen.case("SPLIT.split_copy")
    start, end = case.readbacks[1]
    control = gen.predict(case.steps[:case.target_step] + case.steps[case.target_step + 1:])
    expected = case.expected | {at: value for at, value in control.items() if start <= at < end}
    observed = streams._observe(gen, replace(case, expected=expected))
    assert observed["outputs"][0]["distinguishing_bytes"] > 0
    assert observed["distinguishing_bytes"] == 0


def test_indirect_transfer_avoids_cycle_and_reaches_final_readback():
    from copy import deepcopy

    gen = spec_test.generator(mover(), 0)
    isa = gen.isa
    # A cycle is declared before the path to the host.
    for name, src, dst in (("dead", "source", "sink"), ("back", "sink", "source"),
                           ("hop", "source", "buffer"), ("bridge", "buffer", "local")):
        form = deepcopy(isa.forms["SEND.send"])
        case, = form["cases"]
        case["writes"][0] = deepcopy(case["reads"][0])
        case["reads"][0]["memory"] = src
        case["writes"][0]["memory"] = dst
        isa.forms[name] = form
        isa.fixed[name] = {}
        isa.limits[name] = isa.limits["SEND.send"]
    assert isa.mover_for("source", out=True)[0].key == "hop"
    del isa.forms["bridge"]
    assert isa.mover_for("source", out=True) is None
