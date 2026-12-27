"""A small independent data mover with banked host pitches and gaps between encoded fields."""

from dataclasses import replace

import pytest

from merlin.contracts.isa.encoding import decode_payload
from merlin.contracts.isa.operands import Tile, last
from merlin.contracts.isa.rocc import Command, InstructionCatalog, bits, whole, word
from merlin.contracts.model import Design
from merlin.contracts.numerics.arithmetic import signed
from merlin.oot import spec_test
from merlin.testgen.qualification import streams
from merlin.verification.command_stream import Unset


def mover():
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
