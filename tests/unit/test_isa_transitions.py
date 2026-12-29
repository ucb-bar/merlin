"""An independent two-slot engine, including a don't-care bit beside reserved bits."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from merlin.contracts.isa.encoding import Padding, ReservedBitsError, decode, decode_payload, encode, validate_modes
from merlin.contracts.isa.rocc import Command, InstructionCatalog, bits, word
from merlin.contracts.isa.transitions import Controllers, launch, validate, wait
from merlin.oot import spec_test
from merlin.oot.grading.command_checks import decoded
from merlin.testgen.qualification import protocols
from merlin.testgen.qualification.suite import encodings


def engine():
    class Layout:
        SET = Command(3, rs1=(bits("size", 3, 0), bits("flag", 7)))
        GO = Command(4, rs1=(bits("id", 3, 0),))

    catalog = InstructionCatalog()
    catalog.padding = Padding(ignored_registers={("SET", "set", "rs1"): 1 << 5})
    command = catalog.family(word(0x2B, xlen=32))
    command(Layout.SET, effect="Latch the extent and flag.")
    command(Layout.GO, effect="Consume one slot.")
    rule = launch(["SET"], slots=2, resets={"SET.flag": 0})
    return {"instructions": catalog.build(), "controllers": {"GO": rule}}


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


def test_word_policy_and_legacy_coverage():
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
    machine = Controllers(isa)
    machine.issue_word(0, disabled, registers={"rs1": 16})
    assert machine.issue(1, "GO", {})["values"]["SET.size"] == 0


@pytest.mark.parametrize("rule", [
    launch(["SET"], slots=0), launch(["SET", "SET"], slots=2), launch(["MISSING"], slots=1),
    launch(["SET"], slots=1, resets={"SET.flag": 2}), launch(["SET"], slots=1, resets={"GO.id": 0}),
    launch(["SET"], slots=1, resets={"SET.typo": 0}), wait(["SET"], channel="port"),
])
def test_invalid_controller(rule):
    with pytest.raises(ValueError):
        validate({**engine(), "controllers": {"GO": rule}})
