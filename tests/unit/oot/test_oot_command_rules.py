import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.infra.spike_commands import read
from merlin.oot import designs
from merlin.oot.engines import NotMeasured
from merlin.oot.grading import command_checks, command_rules, phase, rtlchecks
from merlin.oot.grading.dispatch_trace import product_flow
from tests.assertions import raises
from tests.unit.verification.test_renamed_design import renamed

DESIGN = command_rules.declared("gemmini", designs.root() / "gemmini")
RECORDED = Path(__file__).parent / "data/rtlchecks"
ENTRY, RETURN, STACK = 0x80002000, 0x80003000, 0x80100000


def issued(name="matmul_0_40x17x23"):
    return json.loads((RECORDED / f"{name}.json").read_text())["events"]


def problem(events, design=DESIGN):
    return command_rules.problem(events, design)


def test_a_design_without_custom_commands_has_no_rules():
    assert command_rules.declared("atlas", designs.root() / "atlas") is None


def test_a_correct_program_passes_and_each_fault_is_named():
    assert problem(issued()) is None and problem([e for e in issued() if e["op"] != "rocc"]) is None
    assert "no fence follows the last command" in problem([e for e in issued() if e["op"] != "fence"])

    def without(name, form):
        dropped = {c.event for c in command_checks.decoded(DESIGN, issued()) if (c.name, c.form) == (name, form)}
        return problem([event for i, event in enumerate(issued()) if i not in dropped])

    assert "CONFIG.execute has set" in without("CONFIG", "execute") and "PRELOAD.preload has set" in without("PRELOAD", "preload")
    events = issued()
    store = next(e for e in events if e.get("insn", 0) >> 25 == 3)
    store["rs2"] |= 1 << 12  # a row bit that the accumulator does not have
    assert "accumulator access reaches row" in problem(events)


def test_a_command_that_the_spec_does_not_describe_is_a_problem():
    unknown = move(PRELOAD, 32, rs1=16 << 48 | 16 << 32 | 1 << 31), move(COMPUTE, 0xFFFFFFFF, rs1=16 << 48 | 16 << 32)
    assert "cannot be decided" in loaded(*unknown)


CONFIG, MVIN, MVOUT, COMPUTE, PRELOAD = 0, 2, 3, 4, 6
OVERWRITE, ADD = 1 << 31, 3 << 30
WAIT = {"op": "fence", "pc": 0}


def move(funct, local, *, rows=16, cols=16, rs1=0x80400000):
    insn = 0x7B | 3 << 12 | funct << 25
    return {"op": "rocc", "pc": 0, "insn": insn, "rs1": rs1, "rs2": rows << 48 | cols << 32 | local}


def reads(pitch, *, narrow=0):
    return move(CONFIG, 0) | {"rs1": 0x3F800000 << 32 | 16 << 16 | narrow << 2 | 1, "rs2": pitch}


def loaded(*events, design=DESIGN):
    """The recorded program with ``events`` before its last fence. Loads read rows of 64 bytes."""
    recorded = issued()
    last = max(i for i, event in enumerate(recorded) if event["op"] == "fence")
    return problem([*recorded[:last], WAIT, reads(64), *events, *recorded[last:]], design)


def test_two_loads_into_the_same_rows_need_a_fence_unless_both_accumulate():
    other = 0x80410000
    first = move(MVIN, OVERWRITE | 32)
    unordered = "earlier load into it may still be running"
    assert unordered in loaded(first, move(MVIN, ADD | 32, rs1=other))
    assert unordered in loaded(move(MVIN, ADD | 32), move(MVIN, OVERWRITE | 32, rs1=other))
    assert unordered in loaded(first, move(MVIN, ADD | 40, rs1=other))
    assert unordered in loaded(move(MVIN, 32), move(MVIN, 32, rs1=other))
    assert loaded(first, WAIT, move(MVIN, ADD | 32)) is None
    assert loaded(move(MVIN, ADD | 32), move(MVIN, ADD | 32)) is None
    assert loaded(first, move(MVIN, ADD | 48)) is None
    assert loaded(first, move(MVIN, 32)) is None


def test_a_store_of_the_rows_orders_the_loads_around_it():
    first, again = move(MVIN, OVERWRITE | 32), move(MVIN, OVERWRITE | 32, rs1=0x80410000)
    assert loaded(first, move(MVOUT, OVERWRITE | 32, rs1=0x80500000), again, WAIT) is None
    part = move(MVOUT, OVERWRITE | 32, rows=4, rs1=0x80500000)
    assert "earlier load into it may still be running" in loaded(first, part, again, WAIT)


def product(local):
    return [move(PRELOAD, local, rs1=16 << 48 | 16 << 32), move(COMPUTE, 0xFFFFFFFF, rs1=16 << 48 | 16 << 32)]


@pytest.mark.parametrize("design", [DESIGN, renamed(DESIGN)[0]], ids=["gemmini", "renamed"])
def test_a_load_and_a_product_do_not_add_into_two_banks_at_once(design):
    def loaded(*events):
        return globals()["loaded"](*events, design=design)

    mixed = "the banks share one adder"
    bank = 512
    load, other = move(MVIN, ADD), product(ADD | bank)
    assert mixed in loaded(load, *other) and mixed in loaded(*other, load)
    assert mixed in loaded(move(MVIN, ADD | bank - 8), *product(ADD | bank - 32))
    assert loaded(load, WAIT, *other) is None and loaded(*other, WAIT, load) is None
    assert loaded(load, *product(ADD | 32)) is None and loaded(*product(ADD | 32), load) is None
    assert loaded(move(MVIN, OVERWRITE), *other) is None and loaded(load, *product(OVERWRITE | bank)) is None
    assert loaded(load, *product(OVERWRITE), *other) is None
    assert loaded(*other, move(MVIN, OVERWRITE | bank), load) is None
    narrow = reads(64, narrow=1)
    assert mixed in loaded(narrow, move(MVIN, ADD | bank - 32, cols=64), *product(ADD | bank - 112))
    assert loaded(narrow, move(MVIN, ADD | bank - 32, cols=32), *product(ADD | bank - 112)) is None


def undeclared_banks(design):
    software = deepcopy(design.software)
    software["memories"]["accumulator"]["banks"] = None
    return replace(design, software=software)


def test_a_memory_without_declared_banks_has_one_adder_to_wait_for():
    mx = undeclared_banks(command_rules.declared("mx_gemmini", designs.root() / "mx_gemmini"))
    configure = {**move(CONFIG, 0), "rs1": 0x3F800000 << 32 | 1 << 16 | 4, "rs2": 1 << 48}
    preload = move(PRELOAD, 16 | ADD, rs1=16 << 48 | 16 << 32)
    compute = move(COMPUTE, 0xFFFFFFFF, rs1=16 << 48 | 16 << 32 | 16)
    assert "adds into another" not in (problem([configure, preload, compute, WAIT], mx) or "")

    mixed = move(MVIN, ADD), *product(ADD | 512)
    assert "the banks share one adder" in loaded(*mixed)
    assert loaded(*mixed, design=undeclared_banks(DESIGN)) is None


@pytest.mark.parametrize("activation,scale,safe", [(1, 0xBF800000, False), (1, 0x3F800000, True), (0, 0xBF800000, True)])
def test_a_store_does_not_rectify_with_a_negative_scale(activation, scale, safe):
    config = move(CONFIG, 0) | {"rs1": activation << 2 | 2, "rs2": scale << 32 | 16}
    said = loaded(config, move(MVOUT, OVERWRITE, rs1=0x80500000))
    assert said is None if safe else "rectifies before it scales" in said


def test_only_the_bytes_that_a_command_uses_need_a_fence():
    recorded = issued("matmul_bias_0_2x5x5")
    store = next(e for e in recorded if e.get("insn", 0) >> 25 == MVOUT)
    load = next(e for e in recorded if e.get("insn", 0) >> 25 == MVIN)

    def after(command, *events):
        at = recorded.index(command) + 1
        return problem([*recorded[:at], *events, *recorded[at:]])

    row = (store["rs2"] >> 32 & 0xFFFF) * 4  # an int32 row
    host = {"op": "store", "pc": 0, "size": 4}
    assert "may still be storing" in after(store, {**host, "addr": store["rs1"] + row - 4})
    assert after(store, {**host, "addr": store["rs1"] - 4}) is None
    assert after(store, {**host, "op": "load", "addr": load["rs1"]}) is None
    assert "may still be loading" in after(store, {**host, "addr": load["rs1"]})
    assert "may still be loading" in after(load, {**host, "addr": load["rs1"]})
    assert after(store, WAIT, {**host, "addr": store["rs1"]}) is None
    reload = {**load, "rs1": store["rs1"]}
    assert "load host memory that an earlier command may still be storing" in after(store, reload)
    assert after(store, WAIT, reload) is None


@pytest.mark.parametrize("narrow", [0, 1])
def test_a_load_into_the_accumulator_reads_wide_elements_unless_it_narrows_them(narrow):
    last = {"op": "store", "pc": 0, "addr": 0x80400000 + 16 * 4 - 4, "size": 4}
    said = loaded(reads(4096, narrow=narrow), move(MVIN, OVERWRITE | 32), last)
    assert said is None if narrow else "may still be loading" in said


def test_a_failure_shows_no_value_that_the_program_stored():
    events = [e for e in issued() if e["op"] != "fence"]
    store = next(e for e in events if e.get("insn", 0) >> 25 == 3)
    events.append({"op": "load", "pc": 0x80002222, "addr": store["rs1"], "size": 4})
    assert "0x80002222" in problem(events) and f"{store['rs1']:x}" not in problem(events)


def log(*steps):
    lines = [f"core   0: 3 0x0000000080001000 (0x00000013) x1 {RETURN:#018x}"]
    for index, (word, text, effects) in enumerate(steps):
        pc = f"{ENTRY + 4 * index:#018x} ({word:#010x})"
        lines += [f"core   0: {pc} {text}", f"core   0: 3 {pc} {effects}"]
    return [*lines, f"core   0: {RETURN:#018x} (0x00000013) c.nop"]


COMMAND = 0x7B | 3 << 12 | 10 << 15 | 11 << 20
FENCE = 0x0FF0000F, "fence   iorw,iorw", ""


def test_the_log_gives_the_commands_and_the_host_accesses_before_a_fence():
    load = 0x13, "lw      a5, 0(a0)", "x15 0x1 mem 0x0000000080004000"
    store = 0x13, "c.sdsp  a5, 8(sp)", f"mem {STACK:#018x} 0x0000000000000001"
    steps = [load, (0x13, "c.li    a0, 5", "x10 0x5"), (COMMAND, "custom3 a0, a1", ""), load, store, load, FENCE, store]
    events = read(log(*steps), ENTRY, 0x7B)
    assert [event["op"] for event in events] == ["rocc", "store", "load", "fence"]
    assert (events[0]["rs1"], events[1]["addr"], events[1]["size"], events[2]["size"]) == (5, STACK, 8, 4)
    assert read(log(*steps)[:-1], ENTRY, 0x7B) is None


@pytest.mark.parametrize("found,passed,said", [
    (None, True, "exact"), ("no fence follows the last command", False, "unsafe on the hardware: no fence"),
    (NotMeasured("spike", 1), None, "its commands were not measured"),
])
def test_grading_fails_an_exact_program_that_breaks_a_rule(found, passed, said, monkeypatch):
    def measure(*_, **__):
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(command_rules, "measure", measure)
    outcome = SimpleNamespace(passed=True, detail="exact", elf="forward.elf")
    phase._check_commands(outcome, DESIGN, None, None, 1, None)
    assert outcome.passed is passed and said in outcome.detail


def test_a_region_proves_its_device_work_by_loaded_rows():
    output = {"name": "out", "element": "i32", "shape": [16, 16], "output": True, "address": 0x80500000}
    pitch = move(CONFIG, 0) | {"rs1": 2, "rs2": 64}
    full = OVERWRITE | 1 << 29
    written = {"op": "device_store", "pc": 0, "addr": output["address"], "size": 1024}
    events = [reads(64), pitch, move(MVIN, full), move(MVOUT, full, rs1=output["address"]), written, WAIT]

    def flow(*events, loads):
        return product_flow(DESIGN, rtlchecks.Trace("p", [output], list(events), True), loads=loads)

    assert flow(*events, loads=True)["direct_output_bytes"] == 1024
    for events, loads in ((events, False), ([*events[:2], *events[3:]], True), (events[:3], True)):
        with raises(ValueError, contains="no product row reached a readout"):
            flow(*events, loads=loads)
