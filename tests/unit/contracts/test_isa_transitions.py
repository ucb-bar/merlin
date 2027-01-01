"""An independent two-slot engine, including a don't-care bit beside reserved bits."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.encoding import (
    Padding,
    ReservedBitsError,
    decode,
    decode_payload,
    encode,
    validate_modes,
)
from merlin.contracts.isa.rocc import Command, InstructionCatalog, bits, word
from merlin.contracts.isa.transitions import (
    Controllers,
    InvalidSettings,
    NoProgress,
    launch,
    validate,
)
from merlin.oot import spec_test
from merlin.oot.grading import dispatch_commands, pass_checks
from merlin.oot.grading.command_checks import decoded
from merlin.testgen.qualification import protocols
from merlin.testgen.qualification.suite import encodings
from merlin.verification.command_stream import Refuted


def test_shared_body_keeps_distinct_mnemonics_and_decode_order():
    class Layout:
        LEFT = Command(7, rs1=(bits("index", 3, 0),))
        RIGHT = Command(3, rs1=(bits("index", 3, 0),))
        SELECT = Command(1)

    def latch():
        "Latch an index."

    catalog = InstructionCatalog()
    command = catalog.family(word(0x2B, xlen=32))
    command(Layout.LEFT, latch)
    command(Layout.RIGHT, latch)
    with pytest.raises(ValueError, match="fixed layout"):
        command(Layout.SELECT, latch)
    assert [(op.name, op.payloads[0].name) for op in catalog.instructions] == [("LEFT", "left"), ("RIGHT", "right")]


def engine(*, isolate=False):
    class Layout:
        SET = Command(3, rs1=(bits("size", 3, 0), bits("flag", 7)))
        GO = Command(4, rs1=(bits("id", 3, 0),))

    catalog = InstructionCatalog()
    catalog.padding = Padding(ignored_registers={("SET", "set", "rs1"): 1 << 5})
    command = catalog.family(word(0x2B, xlen=32))
    command(Layout.SET, effect="Latch the extent and flag.")
    command(Layout.GO, effect="Consume one slot.")
    if isolate:
        catalog.issue.isolate("SET", when=Symbols().size == 15)
    rule = launch(["SET"], slots=2, resets={"SET.flag": 0})
    return {"instructions": catalog.build(), "controllers": {"GO": rule}}


def test_only_the_last_extent_requires_an_isolated_issue():
    isa = engine(isolate=True)
    c = Controllers(isa)
    c.issue(0, "SET", {"size": 14, "flag": 0})
    c.issue(1, "GO", {"id": 0})
    with pytest.raises(ValueError, match="fence required"):
        c.issue(2, "SET", {"size": 15, "flag": 0})
    c.live.fence()
    c.issue(3, "SET", {"size": 15, "flag": 0})
    with pytest.raises(ValueError, match="fence required"):
        c.issue(4, "GO", {"id": 0})
    c.live.fence()
    assert c.issue(5, "GO", {"id": 0})["values"]["SET.size"] == 15
    isa["instructions"][0]["payloads"][0]["isolate_when"] = "typo == 15"
    with pytest.raises(ValueError, match="typo"):
        validate(isa)


def test_ignored_and_reserved_on_one_payload():
    isa = engine()
    modes = isa["instructions"]
    mode = modes[0]
    rows = dict(encodings(isa))
    protocols.padding(isa, rows)
    assert rows["SET.set"]["padding"]["rs1"] == {"rejected": 26, "ignored": 1}
    assert protocols.controllers(isa, rows)["GO"]["status"] == "checked"
    assert decode_payload(mode, {"rs1": 32}) == decode_payload(mode, {"rs1": 0})
    with pytest.raises(ReservedBitsError):
        decode_payload(mode, {"rs1": 16})
    for size in range(16):
        _, (raw,) = spec_test.words(isa, "SET.set", {"size": size, "flag": 1})
        assert raw & ~32 == 128 + size
    with pytest.raises(ValueError, match="overlap"):
        Padding(ignored_registers={("SET", "set", "rs1"): 1}).apply(modes)
    with pytest.raises(ValueError, match="unknown"):
        Padding(ignored_words={"UNKNOWN": 1}).apply(modes)
    for mask in (0, 1, 32):
        bad = deepcopy(modes)
        bad[0]["payloads"][0]["registers"][0]["padding"]["reserved_zero"] = mask
        with pytest.raises(ValueError, match="classify"):
            validate_modes(bad)


def test_a_selector_must_be_an_encodable_field_value():
    modes = engine()["instructions"]
    form = modes[0]["payloads"][0]
    size = form["registers"][0]["fields"][0]
    size.update(minimum=1, maximum=3, step=2)
    form["selector"] = {"register": "rs1", "field": "size", "value": 2}
    validate_modes(modes)
    for value in (0, 1, 2.0, 4):
        form["selector"]["value"] = value
        with pytest.raises(ValueError, match="selector"):
            validate_modes(modes)
    size["maximum"] = 1
    with pytest.raises(ValueError, match="empty field domain"):
        validate_modes(modes)


def test_word_policy_and_unclassified_coverage():
    mode = dict(id="S", width=8, encoding="word", priority=0, mask=3, match=1,
                operands=[dict(name="x", offset=2, width=4)], operand_domains=[])
    isa = {"instructions": [mode]}
    rows = dict(encodings(isa))
    protocols.padding(isa, rows)
    assert rows["S"]["padding"]["word"] == {"unclassified": 2}
    Padding(ignored_words={"S": 64}).apply([mode])
    validate_modes([mode])
    assert decode([mode], 65) == ("S", {"x": 0})
    with pytest.raises(ReservedBitsError):
        decode([mode], 129)


def test_slot_requirements_follow_encoded_writes_and_reject_misalignment():
    from merlin.oot.grading.command_checks import command_available

    isa = engine()
    isa["instructions"][0]["payloads"][0]["registers"][0]["fields"][0]["step"] = 2
    isa["controllers"]["GO"]["requires"] = "SET and popcount(SET.size) <= 2 and id == 0"
    trace = protocols.controllers(isa, dict(encodings(isa)))["GO"]
    assert trace["status"] == "checked"
    events = [{"op": "rocc", "pc": i, "insn": e["word"], "rs2": 0, **e["registers"]}
              for i, e in enumerate(trace["events"])]
    design = SimpleNamespace(isa=isa)
    assert command_available(design, None, decoded(design, events)).status == "pass"
    state = Controllers(isa)
    state.issue(0, "SET", {"size": 2, "flag": 0})
    with pytest.raises(InvalidSettings):
        state.issue(1, "GO", {"id": 1})
    assert state.issue(2, "GO", {"id": 0})["slot"] == 0
    for value in (1, 14):
        changed = [*events[:1], dict(events[1], rs1=value), *events[2:]]
        assert command_available(design, None, decoded(design, changed)).status == "fail"


def test_setting_read_during_expansion_survives_a_partial_update():
    from merlin.oot.grading.command_checks import command_available

    isa = engine()
    mode = deepcopy(isa["instructions"][0])
    mode.update(id="MODE", match=(5 << 25) | 0x2B, priority=2)
    isa["instructions"].append(mode)
    rule = {"when": {"flag": 0}, "fields": ["size"]}
    isa["controllers"]["GO"]["hold_until_fence"] = {"MODE.set": rule}
    design = SimpleNamespace(isa=isa)
    trace = SimpleNamespace(events=[])

    def push(name, value):
        word = encode(isa["instructions"], name, {"rs1": 1, "rs2": 0, "rd": 0, "xs1": 1, "xs2": 0, "xd": 0})
        trace.events.append({"op": "rocc", "pc": 0, "insn": word, "rs1": value, "rs2": 0})
        return command_available(design, trace, decoded(design, trace.events)).status

    push("MODE", 3)
    push("GO", 0)
    assert push("MODE", 128 | 7) == "pass"
    assert push("MODE", 3) == "pass"
    assert push("MODE", 7) == "fail"
    trace.events.insert(-1, {"op": "fence"})
    assert push("MODE", 3) == "pass"
    rule["fields"] = ["missing"]
    with pytest.raises(ValueError, match="live fields"):
        Controllers(isa)


def test_progress_is_checked_before_consuming_a_slot():
    from merlin.oot.grading.command_checks import command_available, decode_clean

    isa = engine()
    isa["controllers"]["GO"] = launch(["SET"], slots=2, resets={"SET.flag": 0}, progress=Symbols().id > 2)
    trace = protocols.controllers(isa, dict(encodings(isa)))["GO"]
    assert trace["status"] == "checked"
    cases = trace["progress"]["cases"]
    assert [row["can_start"] for row in cases] == [False] * 3 + [True] * 13
    assert [e["registers"]["rs1"] for e in trace["events"] if e["command"] == "GO"] == [3] * 4
    controller = Controllers(isa)
    controller.issue(0, "SET", {"size": 5, "flag": 1})
    for step in (0, 1, 2):
        with pytest.raises(NoProgress):
            controller.issue_word(1, cases[step]["word"], registers=cases[step]["registers"])
    for fields in ({}, {"id": 16}, {"id": True}):
        with pytest.raises(ValueError, match="invalid progress"):
            controller.issue(1, "GO", fields)
    started = controller.issue(2, "GO", {"id": 3})
    assert started["slot"] == 0 and started["values"]["SET.flag"] == 1
    design = SimpleNamespace(isa=isa)
    for case in cases:
        events = [{"op": "rocc", "pc": 0, "insn": case["word"], "rs2": 0, **case["registers"]}]
        commands = decoded(design, events)
        assert decode_clean(design, None, commands).status == "pass"
        check = command_available(design, None, commands)
        assert (check.status == "pass") == case["can_start"]
    isa["controllers"]["GO"]["progress"] = "typo != 1"
    with pytest.raises(ValueError, match="typo"):
        validate(isa)


def test_bad_payload_cannot_advance_or_poison_another_slot():
    isa = engine()
    machine = Controllers(isa)
    word, (raw,) = spec_test.words(isa, "SET.set", {"size": 9, "flag": 1}, perturb_unused=False)
    machine.issue_word(0, word, registers={"rs1": raw})
    with pytest.raises(ReservedBitsError):
        machine.issue_word(1, word, registers={"rs1": 16})
    assert machine.issue(2, "GO", {})["values"] == {"SET": 1, "SET.size": 9, "SET.flag": 1}
    assert machine.issue(3, "GO", {})["unset"] == ["SET"]
    reused = machine.issue(4, "GO", {})
    assert reused["values"] == {"SET": 1, "SET.size": 9, "SET.flag": 0}
    assert reused["writers"] == {"SET": 0, "SET.size": 0, "SET.flag": None}
    with pytest.raises(ValueError, match="incomplete"):
        machine.issue(5, "SET", {"size": 1})


def test_disabled_source_cannot_inject_reserved_bits():
    isa = engine()
    modes = isa["instructions"]
    word, _ = spec_test.words(isa, "SET.set", {"size": 1, "flag": 1})
    name, operands = decode(modes, word)
    disabled = encode(modes, name, {**operands, "xs1": 0})
    event = dict(pc=0, op="rocc", insn=disabled, rs1=16, rs2=0)
    command, = decoded(SimpleNamespace(isa=isa), [event])
    assert command.fields == {"size": 0, "flag": 0}
    assert command.error == "does not send rs1"
    design = SimpleNamespace(isa=isa)
    with pytest.raises(Refuted, match="does not send rs1"):
        list(pass_checks.stream(design, [event]))
    with pytest.raises(Refuted, match="does not send rs1"):
        list(dispatch_commands.issued(design, [(0, disabled, 16, 0)]))
    machine = Controllers(isa)
    machine.issue_word(0, disabled, registers={"rs1": 16})
    assert machine.issue(1, "GO", {})["values"]["SET.size"] == 0


@pytest.mark.parametrize("rule", [
    launch(["SET"], slots=0), launch(["SET", "SET"], slots=2), launch(["MISSING"], slots=1),
    launch(["SET"], slots=1, resets={"SET.flag": 2}), launch(["SET"], slots=1, resets={"GO.id": 0}),
    launch(["SET"], slots=1, resets={"SET.typo": 0}), {"kind": "wait", "issues": ["SET"], "channel": "port", "initial": {}},
])
def test_invalid_controller(rule):
    with pytest.raises(ValueError):
        validate({**engine(), "controllers": {"GO": rule}})


def test_simulator_trials_distinguish_ignored_reserved_and_unclassified():
    from merlin.testgen.qualification.streams import _ignored_trials

    isa = engine()
    fields = {"size": 7, "flag": 1}
    case = SimpleNamespace(steps=[[("SET.set", fields)], [("GO.go", {"id": 0})]])
    clean = {"canonical": {"matched": True}}
    failed = {"canonical": {"matched": False}}
    assert _ignored_trials(isa, [(failed, case), (clean, case)]) == [(clean, case)]
    assert failed["unused_bits"] == "no passing baseline"
    assert clean["ignored_bit_flips"] == 1
    _, (value,) = spec_test.words(isa, "SET.set", fields, perturb_unused="ignored")
    assert value == 128 + 32 + 7
    mode = isa["instructions"][0]
    register, = mode["payloads"][0]["registers"]
    register.pop("padding")
    assert _ignored_trials(isa, [(clean, case)]) == []
    assert clean["unused_bits"] == "no_declared_ignored_bits"
    assert clean["ignored_bit_flips"] == 0


def test_stage_position_is_separate_from_configuration_and_cleared_fields():
    from merlin.contracts.isa.rotations import rotate

    isa, f = engine(), Symbols()
    rule = launch(["SET"], slots=2, resets={"SET.flag": 0}, progress=f.id != 0,
                  rotation=rotate("sums", rows=10, north=f.id == 1, south=f.SET.flag))
    isa["controllers"]["GO"] = rule
    memory = {"sums": {"address_unit": {"kind": "local_row", "bytes": 4}, "bytes": 40}}
    validate(isa, memory)
    table = protocols.controllers(isa, dict(encodings(isa)))["GO"]["rotation"]
    assert not table["sampled_fields"]
    assert len(table["cases"]) == 30
    for case in table["cases"]:
        fields = case["fields"]
        assert case["next_base_rows"] == {"north": 5 * (fields["id"] == 1), "south": 5 * fields["SET.flag"]}
    ctrl = Controllers(isa)
    ctrl.issue(0, "SET", {"size": 2, "flag": 1})
    with pytest.raises(NoProgress):
        ctrl.issue(1, "GO", {"id": 0})
    first = ctrl.issue(2, "GO", {"id": 2})
    assert first["slot"] == 0 and first["rotation"]["next"] == {"north": 0, "south": 1}
    second = ctrl.issue(3, "GO", {"id": 1})
    assert second["slot"] == 1 and second["rotation"]["base_rows"] == {"north": 0, "south": 5}
    assert second["rotation"]["aligned"] is False
    third = ctrl.issue(4, "GO", {"id": 1})
    assert third["slot"] == 0 and third["rotation"]["base_rows"] == {"north": 5, "south": 5}
    assert third["values"]["SET.flag"] == 0 and third["rotation"]["aligned"] is True
    assert third["rotation"]["next"] == first["rotation"]["next"] == {"north": 0, "south": 1}
    with pytest.raises(ValueError, match="actual row store"):
        validate(isa, {})
    rule["rotation"]["rows"] = 12
    with pytest.raises(ValueError, match="actual row store"):
        validate(isa, memory)
    rule["rotation"]["rows"] = 9
    with pytest.raises(ValueError, match="equally sized"):
        validate(isa, memory)
    rule["rotation"]["rows"] = 10
    rule["rotation"]["advance"]["bad"] = "SET.missing"
    with pytest.raises(ValueError, match="missing"):
        validate(isa, memory)


def test_unset_stage_predicate_and_invalid_step():
    from merlin.contracts.isa.rotations import rotate

    isa, f = engine(), Symbols()
    isa["controllers"]["GO"] = launch(["SET"], slots=2, rotation=rotate("sums", rows=10, a=f.id, b=f.SET.flag))
    ctrl = Controllers(isa)
    with pytest.raises(ValueError, match="Boolean"):
        ctrl.issue(0, "GO", {"id": 2})
    sample = ctrl.issue(1, "GO", {"id": 1})
    assert sample["slot"] == 0 and sample["rotation"]["next"] == {"a": 1, "b": None}
    ctrl.issue(2, "SET", {"size": 4, "flag": 0})
    later = ctrl.issue(3, "GO", {"id": 1})
    assert later["rotation"]["base_rows"] == {"a": 5, "b": None}
    assert later["rotation"]["aligned"] is None
