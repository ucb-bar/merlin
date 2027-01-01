"""A small independent data mover with banked host pitches and gaps between encoded fields."""

from dataclasses import replace

import pytest

from merlin.contracts.isa.encoding import decode_payload
from merlin.contracts.isa.operands import Tile, last, update_only, write_outputs
from merlin.contracts.isa.rocc import Command, InstructionCatalog, bits, whole, word
from merlin.contracts.model import Design
from merlin.contracts.numerics.arithmetic import signed
from merlin.oot import spec_test
from merlin.testgen.qualification import streams
from merlin.verification.command_stream import Unset


def mover(*, split=False, mixed=False, adjustable=False):
    layout = (bits("place", 9, 0), bits("height", 17, 12), bits("width", 25, 20))

    class Encoding:
        PITCH = Command(7, rs1=(bits("channel", 0),), rs2=whole("stride"))
        FETCH = Command(9, rs1=whole("address"), rs2=layout)
        SEND = Command(3, rs1=whole("address"), rs2=layout)

    isa = InstructionCatalog()
    command = isa.family(word(0x2B, xlen=32))

    @command.instruction(Encoding, bank="channel")
    def PITCH():
        "Set the pitch of one channel."

    @command.instruction(Encoding)
    def FETCH(address, place, height, width):
        "Fill a rectangle."
        Tile("local", place, height, width)[:] = Tile("host", address, stride=last.pitch[0].stride)

    if adjustable:
        class Rows:
            STEP = Command(13, rs1=(bits("replace_pitch", 3),), rs2=whole("distance"))

        @command.instruction(Rows, name="spacing")
        def STEP(replace_pitch, distance):
            "Update local spacing before a store."
            if replace_pitch:
                update_only(distance)

    row_step = last.spacing.distance if adjustable else None

    @command.instruction(Encoding)
    def SEND(address, place, height, width):
        "Write a rectangle."
        Tile("host", address, stride=last.pitch[1].stride)[:] = Tile("local", place, height, width, stride=row_step)

    if split:
        class Pair:
            SPLIT = Command(11, rs1=(bits("src", 9, 0), bits("left", 19, 10)), rs2=whole("right"))

        @command.instruction(Pair, name="split_copy")
        def SPLIT(src, left, right):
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
    mode = design.isa["instructions"][1]
    layout = mode["payloads"][0]["registers"][1]
    assert layout["padding"] == {"reserved_zero": 0xFC0C0C00, "ignored": 0}
    layout["padding"] = {"reserved_zero": 0, "ignored": 0xFC0C0C00}
    fields = dict(address=40, place=4, height=2, width=3)
    canonical, clean = spec_test.words(design.isa, "FETCH.fetch", fields, perturb_unused=False)
    noisy, stress = spec_test.words(design.isa, "FETCH.fetch", fields)
    assert canonical == noisy and stress != clean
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


def test_omission_keeps_the_full_sentinel_region_and_needs_a_measured_baseline():
    gen = spec_test.generator(mover(), 1)
    program = gen.case("SEND.send")
    evidence = streams._observe(gen, program)
    row = {"selected": 0, "attempts": [evidence], "device": "unmeasured"}
    assert not list(streams._omission_trials(gen, [(row, program)]))
    row["device"] = "matched"
    (_, control), = streams._omission_trials(gen, [(row, program)])
    assert max(control.expected) == max(program.expected)
    assert set(control.expected.values()) == {spec_test.SENTINEL}
    assert control.steps == program.steps[:program.target_step] + program.steps[program.target_step + 1:]
    evidence["omitted_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="prediction changed"):
        list(streams._omission_trials(gen, [(row, program)]))


def test_omission_requires_a_pinned_runner_and_reports_a_failed_arm(monkeypatch, tmp_path):
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="requires a simulator"):
        streams.generate(mover(), tmp_path / "missing", check_omissions=True)
    engine = SimpleNamespace(engine=SimpleNamespace(driver="test"), engine_build={"pinned": True})
    monkeypatch.setattr(streams, "select", lambda *args, **kwargs: engine)

    def run(design, name, folder, *, cases, **kwargs):
        for i, case in enumerate(cases):
            dest = folder / f"{i:03d}"
            dest.mkdir(parents=True)
            (dest / "case.c").write_text(str(case.steps))
            (dest / "case.elf").write_bytes(b"fixture")
            yield SimpleNamespace(passed=folder.name == "canonical" or i != 0, detail="")

    monkeypatch.setattr(spec_test, "run", run)
    report = streams.generate(mover(), tmp_path / "run", engine="fixture", check_omissions=True)
    assert report["execution"] == {"matched": 2}
    assert report["omissions"] == {"failed": 1, "matched": 1}
    assert not report["cases"][0]["omitted"]["matched"]
    assert report["cases"][0]["canonical"]["matched"]


def test_stride_update_changes_one_setting_and_retains_the_store():
    from merlin.testgen.qualification import updates

    design = mover(adjustable=True)
    request, = updates.candidates(design)
    assert request.stride == "distance" and request.flag == "replace_pitch"
    evidence, (full, patched, omitted) = updates.trial(design, spec_test.generator(design, 0), request)
    assert evidence["distinguishing_bytes"] > 0
    assert full.expected == patched.expected != omitted.expected
    step = full.target_step
    assert full.steps[step][-1] == patched.steps[step][-1] == omitted.steps[step][-1]
    assert len(patched.steps[step]) == len(omitted.steps[step]) + 1
    # An indirect host address is outside the scope of a local stride control.
    form = next(row for row in design.isa["instructions"] if row["id"] == "SEND")
    case, = form["payloads"][0]["cases"]
    case["writes"][0]["at"] = case["reads"][0]["stride"]
    assert not list(updates.candidates(design))


def test_failed_patch_cannot_earn_control_credit(monkeypatch, tmp_path):
    from types import SimpleNamespace

    engine = SimpleNamespace(engine=SimpleNamespace(driver="test"), engine_build={"pinned": True})
    monkeypatch.setattr(streams, "select", lambda *args, **kwargs: engine)

    def run(design, name, folder, *, cases, **kwargs):
        assert folder.name != "unpatched"
        for i, case in enumerate(cases):
            dest = folder / f"{i:03d}"
            dest.mkdir(parents=True)
            (dest / "case.c").write_text(str(case.steps))
            (dest / "case.elf").write_bytes(b"fixture")
            yield SimpleNamespace(passed=folder.name != "patched", detail="")

    monkeypatch.setattr(spec_test, "run", run)
    result = streams.generate(mover(adjustable=True), tmp_path / "run", engine="fixture", check_omissions=True)
    assert result["stride_updates"] == {"failed": 1}
    row, = result["updates"]
    assert row["full"]["matched"] and not row["patched"]["matched"] and "unpatched" not in row
