import json

import pytest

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
    "schema": "merlin.cca_target.v1",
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


def test_lift_recovers_operands_fields_loops_and_rtl_links(setup):
    tmp, facts, words, target = setup
    lifted = api.lift(target=target, facts=facts, out=tmp / "out", words=words)
    assert lifted["status"]["reason"] == "ecall" and lifted["status"]["commands"] == 4
    load = next(s for s in lifted["sites"] if s["name"] == "LOAD_CMD")
    assert load["count"] == 3 and load["role"] == "load" and load["loops"] == [0]
    assert load["operands"]["rs2"]["values"] == [0x40, 0x50, 0x60] and load["operands"]["rs2"]["step"] == 16
    assert load["fields"][0]["values"] == [3]
    (loop,) = lifted["loops"]
    assert (loop["header"], loop["entries"], loop["iterations"], loop["commands"]) == (2, 1, 3, 3)
    info = lifted["commands"]["LOAD_CMD"]
    assert info["defined_at"] == "src/acc/ISA.scala:4:7"
    assert [s["id"] for s in info["fields"][0]["rtl"]] == ["operand.io_cmd_rs1.7_4"]
    second = lifted["events"][1]
    assert second["operands"]["rs2"]["value"] == 0x50
    chain = api.report.chain(lifted, second["operands"]["rs2"]["write"])
    assert [w["pc"] for w in chain] == [4, 0]
    assert "LOAD_CMD" in (tmp / "out" / "report.html").read_text()


def test_delay_slot_runs_the_next_instruction_before_the_redirect(setup):
    tmp, facts, words, target = setup
    doc = json.loads(target.read_text())
    doc["machine"]["delay_slots"] = 1
    target.write_text(json.dumps(doc))
    lifted = api.lift(target=target, facts=facts, out=tmp / "slot", words=words)
    # the STORE_CMD after the branch runs in the slot of each taken branch and once after the loop
    assert lifted["commands"]["STORE_CMD"] and sum(s["count"] for s in lifted["sites"] if s["name"] == "STORE_CMD") == 3


def test_delay_slot_count_from_bound_isa(setup):
    from pathlib import Path

    _, facts, _, target = setup
    spec = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
    target.write_text(json.dumps({
        "schema": "merlin.cca_target.v1", "machine": {"pc_unit": "word"},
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


def test_roles_must_name_decoded_commands(setup):
    tmp, facts, _, target = setup
    doc = json.loads(target.read_text())
    doc["roles"]["compute"] = ["NOT_DECODED"]
    target.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="does not decode"):
        load_target(target, facts)
    doc["roles"] = {}
    doc["formats"][0]["names"] = ["MISSING"]
    target.write_text(json.dumps(doc))
    with pytest.raises(LiftError, match="does not decode"):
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
    with pytest.raises(LiftError, match="come from it"):
        load_target(target, facts)


def test_a_payload_form_is_chosen_by_its_selector_and_unknown_when_the_selector_is():
    from merlin.tools.cca.lifting import Layout, _form
    layout = Layout(forms=(("execute", ("rs1", 0, 2, 0)), ("load", ("rs1", 0, 2, 1))))
    assert _form(layout, 0, {"rs1": (0x41, 1, "t1")}) == "load"
    assert _form(layout, 0, {"rs1": (0x40, 1, "t1")}) == "execute"
    assert _form(layout, 0, {"rs1": (None, 1, "t1")}) is None
    assert _form(layout, 0, {"rs1": (3, 1, "t1")}) is None
