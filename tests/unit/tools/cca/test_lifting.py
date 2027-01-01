import json

import pytest

from tests.assertions import raises

from merlin.cli import main
from merlin.tools.cca import api
from merlin.tools.cca.lifting import LiftError, load_target
from merlin.tools.circt import api as circt


def i_type(imm, rs1, f3, rd, op):
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op


def b_type(imm, rs2, rs1, f3):
    imm &= 0x1FFF
    return ((imm >> 12 & 1) << 31) | ((imm >> 5 & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) \
        | ((imm >> 1 & 0xF) << 8) | ((imm >> 11 & 1) << 7) | 0x63


def command(funct, rs1, rs2):
    return (funct << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | 0x7B


PROGRAM = [
    i_type(0x40, 0, 0, 5, 0x13),   # 0: addi x5, x0, 0x40      local address
    i_type(3, 0, 0, 6, 0x13),      # 1: addi x6, x0, 3         trips
    i_type(0x30, 0, 0, 7, 0x13),   # 2: addi x7, x0, 0x30      rows = 3 in rs1[7:4]
    command(2, 7, 5),              # 3: LOAD_CMD rs1=x7, rs2=x5
    i_type(16, 5, 0, 5, 0x13),     # 4: addi x5, x5, 16
    i_type(-1, 6, 0, 6, 0x13),     # 5: addi x6, x6, -1
    b_type(-8, 0, 6, 1),           # 6: bne x6, x0, word 2 (byte offset -8 is four words... halved: -4 words)
    command(3, 0, 0),              # 7: STORE_CMD
    0x00000073,                    # 8: ecall
]
TARGET = {
    "schema": "merlin.cca_target",
    "machine": {"xlen": 32, "pc_unit": "word", "delay_slots": 0, "extensions": ""},
    "commands": {"catalog": "command.io_cmd_funct", "field": [25, 7], "opcode": 0x7B},
    "registers": {"rs1": [15, 5], "rs2": [20, 5]},
    "sources": {"rs1": "io_cmd_rs1"},
    "formats": [{"names": ["LOAD_CMD"], "fields": [{"name": "rows", "from": "rs1", "bits": [4, 4]},
                                                   {"name": "local", "from": "rs2"}]}],
    "roles": {"load": ["LOAD_CMD"], "store": ["STORE_CMD"]},
}


@pytest.fixture()
def setup(tmp_path):
    from pathlib import Path
    fixtures = Path(__file__).resolve().parents[3] / "fixtures" / "circt"
    facts = tmp_path / "facts"
    circt.extract(top="Top", out=facts, source_root=fixtures, hw=fixtures / "accel.generic.mlir", commands=["Top:io_cmd_*"])
    words = tmp_path / "kernel.hex"
    words.write_text("".join(f"{w:08x}\n" for w in PROGRAM))
    target = tmp_path / "cca.json"
    target.write_text(json.dumps(TARGET))
    return tmp_path, facts, words, target


@pytest.mark.parametrize("unit,step", [("word", 1), ("byte", 4)])
def test_lift_recovers_operands_fields_loops_and_rtl_links(setup, unit, step):
    tmp, facts, words, target = setup
    if unit == "byte":
        doc = json.loads(target.read_text())
        doc["machine"]["pc_unit"] = unit
        target.write_text(json.dumps(doc))
        body = [*PROGRAM]
        body[6] = b_type(-16, 0, 6, 1)
        words.write_text("".join(f"{w:08x}\n" for w in body))
    lifted = api.lift(target=target, facts=facts, out=tmp / "out", words=words)
    assert lifted["status"]["reason"] == "ecall" and lifted["status"]["commands"] == 4
    load = next(s for s in lifted["sites"] if s["name"] == "LOAD_CMD")
    assert load["count"] == 3 and load["role"] == "load" and load["loops"] == [0]
    assert load["operands"]["rs2"]["values"] == [0x40, 0x50, 0x60] and load["operands"]["rs2"]["step"] == 16
    assert load["fields"][0]["values"] == [3]
    (loop,) = lifted["loops"]
    assert (loop["header"], loop["entries"], loop["iterations"], loop["commands"]) == (2 * step, 1, 3, 3)
    assert [e["pc"] for e in lifted["events"]] == [3 * step] * 3 + [7 * step]
    info = lifted["commands"]["LOAD_CMD"]
    assert info["defined_at"] == "src/acc/ISA.scala:4:7"
    assert [s["id"] for s in info["fields"][0]["rtl"]] == ["operand.io_cmd_rs1.7_4"]
    second = lifted["events"][1]
    assert second["operands"]["rs2"]["value"] == 0x50
    chain = api.report.chain(lifted, second["operands"]["rs2"]["write"])
    assert [w["pc"] for w in chain] == [4 * step, 0]
    assert "LOAD_CMD" in (tmp / "out" / "report.html").read_text()


def test_lift_retains_the_requested_symbol_at_an_aliased_address(setup):
    from merlin.tools.cca.lifting import lift, load_words

    _, facts, words, target = setup
    program = load_words(words)
    program.symbols = {"mapping_symbol": 0, "device": 0}
    assert lift(program, load_target(target, facts), entry="device")["program"]["entry"] == "device"


@pytest.mark.parametrize(("limit", "kept", "truncated"), [(0, 0, True), (3, 3, True), (4, 4, False)])
def test_lift_only_reports_truncation_when_events_were_omitted(setup, limit, kept, truncated):
    tmp, facts, words, target = setup
    record = api.lift(target=target, facts=facts, out=tmp / "limited", words=words, max_events=limit)
    assert (record["status"]["events_kept"], record["status"]["truncated"]) == (kept, truncated)


def test_batch_keeps_complete_and_bounded_lifts(setup):
    tmp, facts, words, target = setup
    busy = tmp / "busy.hex"
    busy.write_text("0000006f\n")
    out = tmp / "batch"
    assert main(["cca", "batch", "--words", str(words), str(busy), "--budget", "20",
                 "--target", str(target), "--facts", str(facts), "--out", str(out)]) == 0
    bounded, complete = json.loads((out / "index.json").read_text())
    assert bounded["complete"] is False
    assert complete["complete"] is True
    assert complete["commands"] == 4
    assert {row["lift"] for row in (bounded, complete)} == {"kernels/busy/lifted.json", "kernels/kernel/lifted.json"}
    assert all((out / row["lift"]).is_file() for row in (bounded, complete))


def test_json_only_lift_and_comparison(setup):
    tmp, facts, words, target = setup
    lifted = tmp / "json-lift"
    record = api.lift(target=target, facts=facts, out=lifted, words=words, html=False)
    assert api.load(lifted) == record
    assert not (lifted / "report.html").exists()
    comparison = tmp / "json-comparison"
    result = api.compare(lifted, lifted, comparison, html=False)
    assert json.loads((comparison / "compare.json").read_text()) == result
    assert not (comparison / "compare.html").exists()


def test_delay_slot_runs_the_next_instruction_before_the_redirect(setup):
    tmp, facts, words, target = setup
    doc = json.loads(target.read_text())
    doc["machine"]["delay_slots"] = 1
    target.write_text(json.dumps(doc))
    lifted = api.lift(target=target, facts=facts, out=tmp / "slot", words=words)
    # the STORE_CMD after the branch runs in the slot of each taken branch and once after the loop
    assert lifted["commands"]["STORE_CMD"] and sum(s["count"] for s in lifted["sites"] if s["name"] == "STORE_CMD") == 3


@pytest.mark.parametrize("bad_address", [-1, 1 << 32, True, 1.5])
def test_platform_object_base_must_be_a_byte_address_in_the_machine(setup, bad_address):
    _, facts, _, target = setup
    doc = json.loads(target.read_text())
    doc["machine"]["object_base"] = bad_address
    target.write_text(json.dumps(doc))
    with raises(LiftError, contains="machine.object_base must be an unsigned 32-bit byte address"):
        load_target(target, facts)


def test_delay_slot_count_from_bound_isa(setup):
    from pathlib import Path

    _, facts, _, target = setup
    spec = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
    target.write_text(json.dumps({
        "schema": "merlin.cca_target", "machine": {"pc_unit": "word"},
        "spec": {"path": str(spec), "host_registers": "scalar_register"},
        "commands": {"catalog": "command.io_cmd_funct", "field": [0, 32]},
    }))
    assert load_target(target, facts).machine.delay_slots == 1


def test_cli_show_and_compare(setup, capsys):
    tmp, facts, words, target = setup
    assert main(["cca", "lift", "--words", str(words), "--target", str(target), "--facts", str(facts),
                 "--out", str(tmp / "a")]) == 0
    assert main(["cca", "show", str(tmp / "a"), "--event", "1"]) == 0
    out = capsys.readouterr().out
    assert "rs2 = x5 = 0x50, produced by:" in out and "operand.io_cmd_rs1.7_4" in out
    assert main(["cca", "compare", str(tmp / "a"), str(tmp / "a"), "--out", str(tmp / "cmp")]) == 0
    assert json.loads((tmp / "cmp" / "compare.json").read_text())["differences"] == []


def test_comparison_distinguishes_unknown_and_missing_fields_from_agreement(setup):
    import copy

    from merlin.tools.cca.comparison import compare
    from merlin.tools.cca.report import render_comparison

    tmp, facts, words, target = setup
    baseline = api.lift(target=target, facts=facts, out=tmp / "b", words=words)
    assert baseline["status"]["reason"] == "ecall"
    assert compare(baseline, baseline)["coverage"]["complete"]
    candidate = copy.deepcopy(baseline)
    site = next(site for site in candidate["sites"] if site["fields"])
    field = site["fields"][0]
    key = f"{site['role'] or 'unbound'}.{field['name']}"
    field["unknown"] = 1
    candidate["status"]["reason"] = "step budget of 1 instructions reached"

    result = compare(baseline, candidate)
    coverage = result["coverage"]
    assert not coverage["complete"]
    assert coverage["compared_axes"] == len(result["differences"]) + len(result["agreements"])
    assert any(row["key"] == key and "unknown value" in row["b"] for row in coverage["unknown_axes"])
    assert all(row["key"] != key for row in result["agreements"] + result["differences"])
    assert "Comparison coverage" in render_comparison(result)

    for row in candidate["sites"]:
        row["fields"] = []
    result = compare(baseline, candidate)
    assert any(row["key"] == key and row["b"] == "field not observed"
               for row in result["coverage"]["unknown_axes"])


def test_atlas_li_expansion_keeps_source_lines_and_labels(tmp_path):
    from merlin.tools.cca.lifting import load_words

    source = tmp_path / "program.S"
    words = tmp_path / "program.hex"
    source.write_text("entry:\nli x5,0x1800\nnext:\nli x6, -1\nli x7, 0x80000000\necall\n")
    words.write_text("000022b7\n80028293\nfff00313\n800003b7\n00000073\n")
    program = load_words(words, source)
    assert program.symbols == {"entry": 0, "next": 2}
    assert [program.lines[pc][0] for pc in range(5)] == [
        f"{source}:{line}" for line in (2, 2, 4, 5, 6)
    ]

    words.write_text(words.read_text().replace("80028293", "80128293"))
    mismatched = load_words(words, source)
    assert not mismatched.lines and not mismatched.symbols


def test_roles_must_name_decoded_commands(setup):
    tmp, facts, _, target = setup
    doc = json.loads(target.read_text())
    doc["roles"]["compute"] = ["NOT_DECODED"]
    target.write_text(json.dumps(doc))
    with raises(ValueError, contains="does not decode"):
        load_target(target, facts)
    doc["roles"] = {}
    doc["formats"][0]["names"] = ["MISSING"]
    target.write_text(json.dumps(doc))
    with raises(LiftError, contains="does not decode"):
        load_target(target, facts)


def test_a_skipped_call_changes_only_registers_its_code_can_write(tmp_path):
    from merlin.tools.cca.lifting import Program, Target, lift
    from merlin.tools.cca.riscv import Machine

    def jal(offset_words, rd):
        imm = (offset_words * 2) & 0x1FFFFF
        return ((imm >> 20 & 1) << 31) | ((imm >> 1 & 0x3FF) << 21) | ((imm >> 11 & 1) << 20) | ((imm >> 12 & 0xFF) << 12) | (rd << 7) | 0x6F

    words = [
        i_type(7, 0, 0, 6, 0x13),      # 0: addi x6, x0, 7      t1 survives the call
        i_type(9, 0, 0, 10, 0x13),     # 1: addi x10, x0, 9     a0 is written by the callee
        jal(3, 1),                     # 2: jal ra, fn (word 5)
        0x00000073,                    # 3: ecall
        0x00000013,                    # 4: nop
        i_type(1, 0, 0, 10, 0x13),     # 5: fn: addi x10, x0, 1
        i_type(0, 1, 0, 0, 0x67),      # 6: jalr x0, 0(ra)
    ]
    program = Program("fn.hex", "", "words", [], {"fn": 5}, words)
    target = Target("t", Machine(32, "word", 0, "", reset_zero=True), [], {}, {}, {}, ("fn",), (), {}, "", "")
    lifted = lift(program, target)
    assert lifted["status"]["skipped_calls"] == {"fn": 1}
    assert lifted["status"]["registers"].get("x6") == 7 and "x10" not in lifted["status"]["registers"]


def test_applicability_names_rtl_capabilities_one_implementation_lacks(setup):
    tmp, facts, words, target = setup
    doc = json.loads(target.read_text())
    doc["roles"] = {"load": ["LOAD_CMD", "ODD"], "store": ["STORE_CMD"]}
    target.write_text(json.dumps(doc))
    odd = (0b1000011 << 25) | (7 << 15) | (3 << 12) | 0x7B  # funct 0b1000011 matches ODD = b10??011
    other = tmp / "other.hex"
    other.write_text("".join(f"{w:08x}\n" for w in [PROGRAM[0], PROGRAM[2], odd, command(3, 0, 0), 0x00000073]))
    api.lift(target=target, facts=facts, out=tmp / "a", words=words)
    api.lift(target=target, facts=facts, out=tmp / "b", words=other)
    result = api.compare(tmp / "a", tmp / "b", tmp / "cmp")
    (load,) = result["applicability"]["roles"]
    assert load["commands"] == {"a": 3, "b": 1} and load["used"] == {"a": ["LOAD_CMD"], "b": ["ODD"]}
    (candidate,) = load["candidates"]
    assert candidate["for"] == "a" and candidate["adopt"]["command"] == "ODD"
    assert candidate["adopt"]["defined_at"] == "src/acc/ISA.scala:7:7" and candidate["adopt"]["decoded_in"] == ["Ctrl"]
    assert "Applicable hardware capabilities" in (tmp / "cmp" / "compare.html").read_text()


def test_a_design_description_gives_opcode_registers_payload_forms_and_responses(setup):
    """The Gemmini description joins the fixture's LOAD_CMD (funct 2) as MVIN and CONFIG (funct 0) by encoding."""
    from pathlib import Path
    tmp, facts, _, target = setup
    spec = Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini" / "spec"
    doc = {k: v for k, v in TARGET.items() if k not in ("formats", "registers")}
    doc["commands"] = {"catalog": "command.io_cmd_funct", "field": [25, 7]}
    doc["machine"] = {"pc_unit": "word", "delay_slots": 0, "extensions": "", "reset_zero": True}
    doc["spec"] = {"path": str(spec), "host_registers": "host_gpr"}
    target.write_text(json.dumps(doc))
    loaded = load_target(target, facts)
    assert loaded.machine.xlen == 64 and loaded.layouts["LOAD_CMD"].spec == "MVIN"
    assert {p.name: hex(p.match) for p in loaded.patterns}["LOAD_CMD"] == hex((2 << 25) | 0x7B)
    words = [
        i_type(0x40, 0, 0, 5, 0x13),          # addi x5, x0, 0x40
        command(2, 0, 5),                     # LOAD_CMD rs1 = x0, rs2 = x5
        command(2, 0, 5) | (1 << 14) | (9 << 7),  # LOAD_CMD with xd: the response overwrites x9
        0x00000073,
    ]
    program = tmp / "spec.hex"
    program.write_text("".join(f"{w:08x}\n" for w in words))
    lifted = api.lift(target=target, facts=facts, out=tmp / "spec", words=program, registers={"x9": 5})
    load, _ = lifted["events"]
    assert load["form"] == "move_in" and load["operands"]["rs2"]["value"] == 0x40
    assert load["fields"]["host_address"] == 0 and load["fields"]["destination_row"] == 0x40
    assert lifted["commands"]["LOAD_CMD"]["described_as"] == "MVIN"
    assert "x9" not in lifted["status"]["registers"]
    doc["formats"] = TARGET["formats"]
    target.write_text(json.dumps(doc))
    with raises(LiftError, contains="come from it"):
        load_target(target, facts)


def test_a_payload_form_is_chosen_by_its_selector_and_unknown_when_the_selector_is():
    from merlin.tools.cca.lifting import Layout, _form
    layout = Layout(forms=(("execute", ("rs1", 0, 2, 0)), ("load", ("rs1", 0, 2, 1))))
    assert _form(layout, 0, {"rs1": (0x41, 1, "t1")}) == "load"
    assert _form(layout, 0, {"rs1": (0x40, 1, "t1")}) == "execute"
    assert _form(layout, 0, {"rs1": (None, 1, "t1")}) is None
    assert _form(layout, 0, {"rs1": (3, 1, "t1")}) is None


def s_type(imm, rs2, rs1, f3):
    return ((imm >> 5 & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((imm & 31) << 7) | 0x23


MVOUT_WRITES = {"STORE_CMD": {
    "element_bytes": [{"when": "source_is_accumulator and source_read_full", "format": "accumulator"}, {"format": "operand"}],
    "regions": [{
        "address": "host_address",
        "rows": "source_rows",
        "row_bytes": "source_columns * element_bytes",
        "row_stride": "LOAD_CMD.host_address"}]}}  # the latest LOAD_CMD's rs1 stands in for a configured stride
MVOUT_RS2 = (2 << 48) | (4 << 32) | (1 << 31) | (1 << 29)  # 2 rows of 4 full-width accumulator elements


def _spec_target(target, writes):
    from pathlib import Path
    spec = Path(__file__).resolve().parents[4] / "examples" / "designs" / "gemmini" / "spec"
    doc = {k: v for k, v in TARGET.items() if k not in ("formats", "registers")}
    doc["commands"] = {"catalog": "command.io_cmd_funct", "field": [25, 7]}
    doc["machine"] = {"pc_unit": "word", "delay_slots": 0, "extensions": "", "reset_zero": True}
    doc["spec"] = {"path": str(spec), "host_registers": "host_gpr"}
    doc["memory_writes"] = writes
    target.write_text(json.dumps(doc))


def _mvout_program(tmp, with_stride: bool):
    words = [
        i_type(0x100, 0, 0, 5, 0x13),     # 0: addi x5, x0, 0x100     host address
        i_type(0x7F, 0, 0, 6, 0x13),      # 1: addi x6, x0, 0x7f
        s_type(0, 6, 5, 3),               # 2: sd x6, 0(x5)           inside the MVOUT footprint
        s_type(0x40, 6, 5, 3),            # 3: sd x6, 0x40(x5)        outside it
        command(2, 8, 0) if with_stride else 0x13,  # 4: LOAD_CMD rs1 = x8 (0x20), or nop
        command(3, 5, 7),                 # 5: STORE_CMD rs1 = x5, rs2 = x7
        i_type(0, 5, 3, 9, 0x03),         # 6: ld x9, 0(x5)
        i_type(0x40, 5, 3, 10, 0x03),     # 7: ld x10, 0x40(x5)
        b_type(8, 6, 10, 1),              # 8: bne x10, x6, word 12
        b_type(4, 6, 9, 0),               # 9: beq x9, x6, word 11
        0x00000073,                       # 10: ecall
        0x00000073,                       # 11: ecall
    ]
    program = tmp / f"mvout{int(with_stride)}.hex"
    program.write_text("".join(f"{w:08x}\n" for w in words))
    return program


def test_a_command_that_writes_memory_makes_its_footprint_unknown(setup):
    tmp, facts, _, target = setup
    _spec_target(target, MVOUT_WRITES)
    regs = {"x7": MVOUT_RS2, "x8": 0x20}
    lifted = api.lift(target=target, facts=facts, out=tmp / "w", words=_mvout_program(tmp, True), registers=regs)
    store = lifted["events"][1]
    assert store["memory"] == {"ranges": [[0x100, 0x110], [0x120, 0x130]], "regions": [
        {"address": 0x100, "rows": 2, "row_bytes": 16, "row_stride": 0x20, "element_bytes": 4, "bytes": 32}]}
    st = lifted["status"]
    assert st["reason"].startswith("branch on an unknown value") and st["pc"] == 9  # x10 kept its stored value
    notes = [lifted["writes"][str(w)]["note"] for w in st["writes"]]
    assert "accelerator wrote memory [0x100, 0x130) (STORE_CMD, 2 rows of 16 bytes every 32)" in notes
    assert st["memory_writes"] == {"commands": 1, "bytes": 32, "unbounded": 0} and st["assumptions"] == []

    # assumed taken, the branch goes to word 11; the assumption is part of the result
    lifted = api.lift(target=target, facts=facts, out=tmp / "a", words=_mvout_program(tmp, True), registers=regs,
                      assume_branches={9: True})
    st = lifted["status"]
    assert (st["reason"], st["pc"]) == ("ecall", 11)
    assert st["assumptions"] == [{"kind": "branch direction", "pc": 9, "text": "beq s1, t1, +4", "taken": True,
                                  "applied": 1, "from": "given"}]
    assert "branch at 0x9 (beq s1, t1, +4) taken" in (tmp / "a" / "report.html").read_text()

    # without an earlier LOAD_CMD the stride is unknown: every byte may have been written
    lifted = api.lift(target=target, facts=facts, out=tmp / "u", words=_mvout_program(tmp, False), registers=regs)
    st = lifted["status"]
    assert st["pc"] == 8 and st["memory_writes"]["unbounded"] == 1
    assert lifted["events"][0]["memory"] == {"unbounded": "row_stride LOAD_CMD.host_address is unknown"}
    notes = [lifted["writes"][str(w)]["note"] for w in st["writes"]]
    assert ("accelerator may have written any memory except nothing "
            "(STORE_CMD: row_stride LOAD_CMD.host_address is unknown)") in notes



UNKNOWN_LOOP = [
    i_type(3, 0, 0, 6, 0x13),      # 0: addi x6, x0, 3         trips
    b_type(4, 0, 8, 1),            # 1: bne x8, x0, word 3     x8 is unknown
    command(2, 7, 5),              # 2: LOAD_CMD
    i_type(-1, 6, 0, 6, 0x13),     # 3: addi x6, x6, -1
    b_type(-6, 0, 6, 1),           # 4: bne x6, x0, word 1
    i_type(0, 9, 0, 0, 0x67),      # 5: jalr x0, 0(x9)         x9 is unknown
    0x00000073,                    # 6: ecall
    0x00000073,                    # 7: ecall
]


def test_decisions_on_unknown_values_apply_per_execution_and_are_reported_with_their_source(setup):
    from merlin.tools.cca.lifting import ExecutedPath

    tmp, facts, _, target = setup
    words = tmp / "unknown.hex"
    words.write_text("".join(f"{w:08x}\n" for w in UNKNOWN_LOOP))

    def lift(name, **decisions):
        lifted = api.lift(target=target, facts=facts, out=tmp / name, words=words, **decisions)
        return lifted["status"], sum(s["count"] for s in lifted["sites"] if s["name"] == "LOAD_CMD")

    st, loads = lift("none")
    assert (st["reason"], st["pc"], loads) == ("branch on an unknown value (bne x8, x0, +4)", 1, 0)

    st, _ = lift("jump", assume_branches={1: True})  # the jump through x9, never written, stops
    assert (st["reason"].startswith("indirect jump through unknown s1"), st["pc"], st["unknown"]) == (True, 5, [])

    # given: taken at every execution but the second; the jump's target for every execution
    st, loads = lift("given", assume_branches={(1, 2): False, 1: True}, assume_jumps={5: 7})
    assert (st["reason"], st["pc"], loads) == ("ecall", 7, 1)
    assert [{k: a[k] for k in ("pc", "kind", "applied", "from")} | {"visits": a.get("visits")}
            for a in st["assumptions"]] == [
        {"pc": 1, "kind": "branch direction", "applied": 2, "from": "given", "visits": None},
        {"pc": 1, "kind": "branch direction", "applied": 1, "from": "given", "visits": [[2, 2]]},
        {"pc": 5, "kind": "jump target", "applied": 1, "from": "given", "visits": None}]

    # an execution path decides each execution as it went, and every decision taken is reported
    path = ExecutedPath({1: bytearray([1, 0, 0]), 4: bytearray([1, 1, 0])}, {5: [7]})
    st, loads = lift("path", path=path)
    assert (st["reason"], st["pc"], loads) == ("ecall", 7, 2)
    assert st["assumptions"] == [
        {"kind": "branch direction", "pc": 1, "text": "bne x8, x0, +4", "taken": False, "visits": [[2, 3]],
         "applied": 2, "from": "trace"},
        {"kind": "branch direction", "pc": 1, "text": "bne x8, x0, +4", "taken": True, "visits": [[1, 1]],
         "applied": 1, "from": "trace"},
        {"kind": "jump target", "pc": 5, "text": "jalr x0, 0(x9)", "target": 7, "visits": [[1, 1]], "applied": 1,
         "from": "trace"}]
    # a given decision wins over the path
    st, _ = lift("both", path=path, assume_branches={(1, 3): True})
    assert [(a["from"], a["visits"]) for a in st["assumptions"] if a["pc"] == 1] == \
        [("given", [[3, 3]]), ("trace", [[2, 2]]), ("trace", [[1, 1]])]

    # a path that runs out leaves the stop in place; a computed transfer off the path stops the lift
    st, _ = lift("short", path=ExecutedPath({1: bytearray([1])}))
    assert (st["reason"].startswith("branch on an unknown value"), st["pc"]) == (True, 1)
    st, _ = lift("off", path=ExecutedPath({1: bytearray([1, 1, 1]), 4: bytearray([1, 0])}))
    assert st["reason"] == "left the executed path at bne x6, x0, -6: execution 2 went to 0x1; in the trace it went to 0x5"
    assert main(["cca", "lift", "--words", str(words), "--target", str(target), "--facts", str(facts), "--out",
                 str(tmp / "cli"), "--assume-branch", "1=taken", "--assume-branch", "1@2=not-taken"]) == 0

def test_values_computed_from_the_chosen_stack_pointer_are_not_stated(setup):
    from merlin.tools.cca.lifting import Program, lift
    _, facts, _, target = setup
    doc = json.loads(target.read_text())
    doc["machine"]["pc_unit"] = "byte"
    target.write_text(json.dumps(doc))
    words = [i_type(-64, 2, 0, 10, 0x13),  # addi x10, sp, -64
             command(2, 10, 0),            # LOAD_CMD rs1 = x10
             0x00000073]
    image = bytearray(b"".join(w.to_bytes(4, "little") for w in words))
    program = Program("p.elf", "", "elf", [(0x1000, image, "text")], {"main": 0x1000})
    lifted = lift(program, load_target(target, facts))
    load = lifted["events"][0]
    assert (load["operands"]["rs1"]["value"], load["operands"]["rs1"]["relative"]) == (None, True)
    assert load["fields"]["rows"] is None and lifted["sites"][0]["operands"]["rs1"]["unknown"] == 1
    assert "x10" not in lifted["status"]["registers"] and "x2" not in lifted["status"]["registers"]
    # a given stack pointer is the program's own, and values from it are stated
    lifted = lift(program, load_target(target, facts), registers={"x2": 0x8000})
    assert lifted["events"][0]["operands"]["rs1"]["value"] == 0x8000 - 64


def test_memory_writes_must_name_spec_fields_and_decoded_commands(setup):
    _, facts, _, target = setup
    store = MVOUT_WRITES["STORE_CMD"]
    _spec_target(target, {"STORE_CMD": {**store, "regions": [{**store["regions"][0], "address": "host_adress"}]}})
    with raises(LiftError, contains="host_adress is not a field"):
        load_target(target, facts)
    _spec_target(target, {"NOT_DECODED": {"unbounded": "-"}})
    with raises(LiftError, contains="does not decode"):
        load_target(target, facts)


def test_local_memories_must_agree_with_the_rtl_storage(setup):
    from merlin.tools.circt.facts import FactSet
    _, facts, _, target = setup
    _spec_target(target, {})
    doc = json.loads(target.read_text())
    storage = next(f.id for f in FactSet.read(facts / "facts.json").of_kind("storage"))
    doc["local_addresses"] = {"row": "_row", "select": "_is_accumulator", "memories": [["scratchpad", storage]]}
    target.write_text(json.dumps(doc))
    # the fixture has 2 banks of 1024 64-bit rows; the Gemmini spec's scratchpad has 4 banks of 4096 128-bit rows
    with raises(LiftError, contains="banks 4 (spec) vs 2 (RTL); rows per bank 4096 (spec) vs 1024"):
        load_target(target, facts)


def test_register_array_effects_use_rtl_geometry_and_refuse_drift():
    from types import SimpleNamespace

    from merlin.contracts.isa.command_effects import effect_memories
    from merlin.tools.cca.effects import EffectError
    from merlin.tools.circt.facts import Fact, FactSet

    design = SimpleNamespace(software={"configuration": {}}, configuration=None, numerics={"formats": {}})
    stage = Fact("register_array.Top.weights", "register_array", "", {
        "instance": "Top", "shape": [4, 8], "element_bits": 8,
    })
    declaration = {"weights": {"rtl": stage.id, "rows": "4", "row_bytes": "8", "allow_missing": True}}
    assert effect_memories(declaration, design, FactSet("x", "Top", {}, []))["weights"] is None
    facts = FactSet("x", "Top", {}, [stage])
    memory = effect_memories(declaration, design, facts)["weights"]
    assert (memory.rows, memory.row_bytes, memory.instance) == (4, 8, "Top")
    stage.value["shape"] = [4, 16]
    with raises(EffectError, contains="disagree with RTL registers"):
        effect_memories(declaration, design, facts)


LOOPS = {"STORE_CMD": {
    "configured_by": ["LOAD_CMD"], "slots": 2, "source": "the fixture",
    "values": {"n": "LOAD_CMD.rows", "at": "LOAD_CMD.local", "prev": "ODD.x"},
    "shape": ["n"], "addresses": ["at", "prev"],
    "unrolls_when": "n > 0", "unrolls_to": {"LOAD_CMD": "n * 2"},
    "overwrites": {"ODD": "go"}}}


def test_a_hardware_loop_takes_its_configuration_from_its_own_slot(setup, capsys):
    tmp, facts, _, target = setup
    doc = json.loads(target.read_text())
    doc["formats"] += [{"names": ["STORE_CMD"], "fields": [{"name": "go", "from": "rs1"}]},
                       {"names": ["ODD"], "fields": [{"name": "x", "from": "rs1"}]}]
    doc["hardware_loops"] = LOOPS
    target.write_text(json.dumps(doc))
    words = [i_type(0x30, 0, 0, 5, 0x13),   # 0: addi x5, x0, 0x30    rows = 3
             i_type(0x40, 0, 0, 6, 0x13),   # 1: addi x6, x0, 0x40
             i_type(5, 0, 0, 7, 0x13),      # 2: addi x7, x0, 5
             command(0b1000011, 7, 0),      # 3: ODD x = 5
             command(2, 5, 6),              # 4: LOAD_CMD, configures slot 0
             i_type(1, 0, 0, 8, 0x13),      # 5: addi x8, x0, 1
             command(3, 8, 0),              # 6: STORE_CMD, launch 0 in slot 0; ODD is overwritten
             command(3, 8, 0),              # 7: STORE_CMD, launch 1 in slot 1, never configured
             command(2, 5, 0),              # 8: LOAD_CMD, configures slot 0 again
             command(3, 8, 0),              # 9: STORE_CMD, launch 2 in slot 0
             0x00000073]
    program = tmp / "loops.hex"
    program.write_text("".join(f"{w:08x}\n" for w in words))
    lifted = api.lift(target=target, facts=facts, out=tmp / "l", words=program)
    first, second, third = lifted["hardware_loops"]
    assert lifted["status"]["hardware_loops"] == {"STORE_CMD": 3}
    assert (first["slot"], first["shape"], first["addresses"]) == (0, {"n": 3}, {"at": 0x40, "prev": 5})
    assert first["configured_by"] == {"LOAD_CMD": 4} and first["missing"] == [] and first["unknown"] == {}
    assert first["unrolls_to"] == {"LOAD_CMD": 6} and first["flags"] == {"go": 1}
    assert lifted["events"][first["event"]]["loop"] == 0
    assert (second["slot"], second["missing"], second["configured_by"]) == (1, ["LOAD_CMD"], {"LOAD_CMD": None})
    assert second["unknown"] == {"n": "LOAD_CMD not issued for this slot", "at": "LOAD_CMD not issued for this slot",
                                 "prev": "an input is unknown", "unrolls_to": "n > 0 is unknown"}
    assert second["unrolls_to"] == {"LOAD_CMD": None}
    assert (third["slot"], third["addresses"]["at"], third["configured_by"]) == (0, 0, {"LOAD_CMD": 8})
    assert main(["cca", "show", str(tmp / "l")]) == 0
    out = capsys.readouterr().out
    assert "hardware loops: STORE_CMD x3" in out and "STORE_CMD #1 at 0x7: n=unknown" in out
    assert main(["cca", "show", str(tmp / "l"), "--event", str(second["event"])]) == 0
    assert "not configured for this slot: LOAD_CMD" in capsys.readouterr().out


def test_values_a_retiring_loop_clears_return_to_their_reset_value_in_its_slot(setup):
    tmp, facts, _, target = setup
    doc = json.loads(target.read_text())
    doc["formats"] += [{"names": ["STORE_CMD"], "fields": [{"name": "go", "from": "rs1"}]}]
    doc["hardware_loops"] = {"STORE_CMD": {
        "configured_by": ["LOAD_CMD"], "slots": 2, "resets": {"LOAD_CMD": 0, "LOAD_CMD.local": 0},
        "values": {"n": "LOAD_CMD.rows", "at": "LOAD_CMD.local", "issued": "LOAD_CMD"},
        "shape": ["n", "issued"], "addresses": ["at"]}}
    target.write_text(json.dumps(doc))
    words = [i_type(0x30, 0, 0, 5, 0x13),   # 0: addi x5, x0, 0x30    rows = 3
             i_type(0x40, 0, 0, 6, 0x13),   # 1: addi x6, x0, 0x40
             command(2, 5, 6),              # 2: LOAD_CMD, configures slot 0
             command(3, 0, 0),              # 3: STORE_CMD, launch 0 in slot 0
             command(3, 0, 0),              # 4: STORE_CMD, launch 1 in slot 1: only its reset values
             command(3, 0, 0),              # 5: STORE_CMD, launch 2 in slot 0: rows kept, local cleared
             0x00000073]
    program = tmp / "resets.hex"
    program.write_text("".join(f"{w:08x}\n" for w in words))
    first, second, third = api.lift(target=target, facts=facts, out=tmp / "l", words=program)["hardware_loops"]
    assert (first["shape"], first["addresses"], first["missing"]) == ({"n": 3, "issued": 1}, {"at": 0x40}, [])
    assert (second["shape"], second["addresses"]) == ({"n": None, "issued": 0}, {"at": 0})
    assert (third["shape"], third["addresses"], third["missing"]) == ({"n": 3, "issued": 0}, {"at": 0}, ["LOAD_CMD"])
    doc["hardware_loops"]["STORE_CMD"]["resets"] = {"LOAD_CMD.rowz": 0}
    target.write_text(json.dumps(doc))
    with raises(LiftError, contains="resets 'LOAD_CMD.rowz' is not an integer value of a configuring command"):
        load_target(target, facts)


def test_a_banked_form_keeps_its_latest_values_per_selector_value():
    from types import SimpleNamespace

    from merlin.tools.cca.lifting import _remember
    target, latest, relative = SimpleNamespace(banks={"CFG.load": "state"}, partial_updates={}), {}, set()
    _remember(target, latest, relative, "CFG", {"load.state": 1, "load.stride": 64}, set())
    _remember(target, latest, relative, "CFG", {"load.state": 2, "load.stride": 8}, {"load.stride"})
    assert latest == {"CFG.load.state": 2, "CFG.load.stride": 8, "CFG.load.state1.state": 1,
                      "CFG.load.state1.stride": 64, "CFG.load.state2.state": 2, "CFG.load.state2.stride": 8}
    assert relative == {"CFG.load.stride", "CFG.load.state2.stride"}
    _remember(target, latest, relative, "CFG", {"load.state": None, "load.stride": 4}, set())  # any bank
    assert latest == {"CFG.load.state": None, "CFG.load.stride": 4, "CFG.load.state1.state": None,  # set, now unknown
                      "CFG.load.state1.stride": None, "CFG.load.state2.state": None, "CFG.load.state2.stride": None}


def test_exploration_bounds_unknown_branch_visits_without_guessing_jump_targets(setup):
    tmp, facts, _, target = setup
    words = tmp / "explore.hex"
    words.write_text("".join(f"{word:08x}\n" for word in UNKNOWN_LOOP))
    runs = api.explore(target=target, facts=facts, words=words, out=tmp / "paths",
                       max_runs=3, max_assumptions=2)
    root, fallthrough, taken = runs["runs"]
    assert root["unresolved_branch"] == {"pc": 1, "visit": 1}
    assert fallthrough["commands"] == 3
    assert fallthrough["assumptions"][0]["taken"] is False
    assert taken["assumptions"][0]["taken"] is True
    for row, direction in ((fallthrough, False), (taken, True)):
        assert row["derived_branches"] == [{"pc": 1, "visit": visit, "taken": direction} for visit in (2, 3)]
        assert row["unresolved_branch"] is None
    assert runs["pending_paths"] == 0
    words.write_text(f"{UNKNOWN_LOOP[5]:08x}\n")
    deeper = api.explore(target=target, facts=facts, words=words, out=tmp / "deeper")
    jump, = deeper["runs"]
    assert jump["reason"].startswith("indirect jump through unknown")
    assert jump["unresolved_branch"] is None
    assert deeper["pending_paths"] == 0


def test_exploration_reopens_comparison_after_an_unknown_register_write(setup):
    tmp, facts, _, target = setup
    words = tmp / "fresh.hex"
    fresh = [*UNKNOWN_LOOP[:3], i_type(0, 9, 0, 8, 0x03), *UNKNOWN_LOOP[3:]]
    fresh[5] = b_type(-8, 0, 6, 1)  # next iteration returns to branch at word 1
    words.write_text("".join(f"{word:08x}\n" for word in fresh))
    runs = api.explore(target=target, facts=facts, words=words, out=tmp / "fresh", max_runs=3)
    for row in runs["runs"][1:]:
        assert row["unresolved_branch"] == {"pc": 1, "visit": 2}
        assert not row["derived_branches"]


@pytest.mark.parametrize("copy", [i_type(0, 8, 0, 7, 0x13), (8 << 20) | (7 << 7) | 0x33])
def test_exploration_tracks_an_unknown_value_across_exact_register_copies(setup, copy):
    tmp, facts, _, target = setup
    words = tmp / "copied.hex"
    program = [
        i_type(0, 9, 0, 8, 0x03),  # x8 = unknown load
        b_type(2, 0, 8, 4),        # blt x8, x0, next
        copy,                     # mv x7, x8
        i_type(1, 0, 0, 8, 0x13),  # x8 = 1, x7 still holds the original value
        b_type(2, 7, 0, 5),        # bge x0, x7, next
        b_type(2, 0, 7, 4),        # blt x7, x0, next
        0x73,
    ]
    words.write_text("".join(f"{word:08x}\n" for word in program))
    runs = api.explore(target=target, facts=facts, words=words, out=tmp / "copied", max_runs=5)
    root, fallthrough, taken, *zero_paths = runs["runs"]
    assert root["unresolved_branch"] == {"pc": 1, "visit": 1}
    assert fallthrough["unresolved_branch"] == {"pc": 4, "visit": 1}
    assert taken["derived_branches"] == [{"pc": pc, "visit": 1, "taken": True} for pc in (4, 5)]
    assert len(zero_paths) == 2
    for row in zero_paths:
        assert row["derived_branches"] == [{"pc": 5, "visit": 1, "taken": False}]
    assert all(row["reason"] == "ecall" for row in (taken, *zero_paths))


def test_branch_exploration_uses_the_signed_and_unsigned_value_bounds(setup):
    tmp, facts, _, target = setup
    words = tmp / "bounds.hex"
    program = [
        i_type(0, 9, 0, 8, 0x03),   # x8 = unknown load
        b_type(8, 0, 8, 6),          # bltu x8, x0, impossible
        i_type(-1, 0, 0, 7, 0x13),  # x7 = unsigned maximum
        b_type(4, 8, 7, 6),          # bltu x7, x8, impossible
        0x73,
        0x00100073,                  # unreachable ebreak
    ]
    words.write_text("".join(f"{word:08x}\n" for word in program))
    report = api.explore(target=target, facts=facts, words=words, out=tmp / "bounds")
    row, = report["runs"]
    assert row["reason"] == "ecall"
    assert not row["assumptions"]
    assert row["derived_branches"] == [{"pc": pc, "visit": 1, "taken": False} for pc in (1, 3)]
