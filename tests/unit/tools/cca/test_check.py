"""``merlin cca check``: the commands of a lifted program that a design forbids a compiler to emit."""

import json
from pathlib import Path

from merlin.cli import main
from merlin.contracts import load_design
from merlin.tools.cca import api
from merlin.tools.circt.facts import Fact, FactSet

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def command(funct, rs1=0, rs2=0):
    return (funct << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | 0x7B


def binding(tmp_path, design="gemmini"):
    """RTL facts whose command catalog decodes ``design``'s words under the RTL names, and a target."""
    spec = load_design(DESIGNS / design / "spec")
    rtl = {"MVIN": "LOAD_CMD", "MVOUT": "STORE_CMD"}
    entries = [{"compare": "==", "pattern": "b" + format(ins["match"] >> 25, "07b"), "value": ins["match"] >> 25,
                "name": rtl.get(ins["id"], ins["id"]), "defined_at": None, "decoded_in": ["Decoder"]}
               for ins in spec.isa["instructions"]]
    facts = tmp_path / "facts"
    facts.mkdir()
    FactSet("test", "Top", {}, [Fact("command.funct", "command", "", {"source": "Top:funct", "field_width": 7,
                                                                       "entries": entries})]).write(facts / "facts.json")
    target = tmp_path / "cca.json"
    target.write_text(json.dumps({
        "schema": "merlin.cca_target", "spec": {"path": str(DESIGNS / design / "spec"), "host_registers": "host_gpr"},
        "machine": {"pc_unit": "word"}, "commands": {"catalog": "command.funct", "field": [25, 7]}}))
    return target, facts


def words(tmp_path, *program):
    path = tmp_path / "program.hex"
    path.write_text("".join(f"{w:08x}\n" for w in program))
    return path


def test_forbidden_commands_are_reported_with_pc_class_and_rule(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    target, facts = binding(tmp_path)
    program = words(tmp_path, command(2), command(9), command(8), command(3))  # MVIN, LOOP_WS config, LOOP_WS, MVOUT
    r = api.check(target=target, facts=facts, words=program)
    assert [(f["pc"], f["class"], f["instruction"], f["executed"]) for f in r["findings"]] == [
        (1, "LOOP_WS_CONFIG_BOUNDS", "LOOP_WS_CONFIG_BOUNDS", 1), (2, "LOOP_WS", "LOOP_WS", 1)]
    assert [f["rule"] for f in r["findings"]] == ["isa.LOOP_WS_CONFIG_BOUNDS.hw_ctrl", "isa.LOOP_WS.hw_ctrl"]
    assert r["findings"][1]["reason"].startswith("experiment excludes hardware-controlled instructions")
    assert r["lift"]["commands"] == 4 and len(r["forbidden"]) == 15


def test_study_can_exclude_either_designs_loops(tmp_path, monkeypatch):
    target, facts = binding(tmp_path, "mx_gemmini")
    mx = {ins["id"]: ins["match"] >> 25 for ins in load_design(DESIGNS / "mx_gemmini" / "spec").isa["instructions"]}
    program = words(tmp_path, *(command(mx[name]) for name in (
        "LOOP_WS_CONFIG_SCALES", "LOOP_WS_CONFIG_BOUNDS", "LOOP_WS_CONFIG_ADDRS_AB", "LOOP_WS_CONFIG_KMIX",
        "LOOP_WS", "LOOP_CONV_WS")))
    r = api.check(target=target, facts=facts, words=program)
    assert (r["target"], r["forbidden"], r["findings"]) == ("mx_gemmini", [], [])
    assert r["lift"]["commands"] == 6
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    assert len(api.check(target=target, facts=facts, words=program)["findings"]) == 6
    (tmp_path / "gemmini").mkdir()
    gemmini, gemmini_facts = binding(tmp_path / "gemmini")
    loops = words(tmp_path, command(mx["LOOP_WS"]), command(mx["LOOP_CONV_WS"]))
    assert [f["instruction"] for f in api.check(target=gemmini, facts=gemmini_facts, words=loops)["findings"]] == [
        "LOOP_WS", "LOOP_CONV_WS"]


def test_a_program_without_them_is_clean_and_the_command_exits_accordingly(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    target, facts = binding(tmp_path)
    clean = words(tmp_path, command(2), command(3))
    assert api.check(target=target, facts=facts, words=clean)["findings"] == []
    argv = ["cca", "check", "--target", str(target), "--facts", str(facts)]
    assert main([*argv, "--words", str(clean)]) == 0
    assert "0 forbidden command(s)" in capsys.readouterr().out
    assert main([*argv, "--words", str(words(tmp_path, command(15)))]) == 1
    assert "LOOP_CONV_WS" in capsys.readouterr().out


def test_the_policy_comes_from_the_given_design(tmp_path):
    target, facts = binding(tmp_path)
    program = words(tmp_path, command(8))
    r = api.check(target=target, facts=facts, words=program, design=DESIGNS / "atlas" / "spec")
    assert (r["target"], r["forbidden"], r["findings"]) == ("atlas", [], [])


def test_reserved_bits_follow_the_selected_payload_even_after_the_event_limit(tmp_path):
    target, facts = binding(tmp_path)
    program = words(tmp_path, command(0, rs1=1), command(0, rs1=1))
    for value in (1, 33):
        result = api.check(target=target, facts=facts, words=program, registers={"x1": value}, max_events=0)
        errors = [(f["rule"], f["pc"]) for f in result["findings"]]
        assert errors == ([] if value == 1 else [("isa.CONFIG.load.padding", 0), ("isa.CONFIG.load.padding", 1)])


def test_disabled_payloads_are_distinct_from_study_policy(tmp_path):
    target, facts = binding(tmp_path)
    config = command(0, rs1=1)
    for selector in range(4):
        r = api.check(target=target, facts=facts, words=words(tmp_path, config), registers={"x1": selector},
                      max_events=0)
        assert [f["rule"] for f in r["findings"]] == (["isa.CONFIG.normalization.availability"] if selector == 3 else [])
        assert not r["unresolved"]
    r = api.check(target=target, facts=facts, words=words(tmp_path, config))
    assert not r["findings"] and r["unresolved"][0]["pc"] == 0
    r = api.check(target=target, facts=facts, words=words(tmp_path, 0x73, command(23)))
    assert [(f["rule"], f["executed"]) for f in r["findings"]] == [("isa.STORE_SPAD.store_spad.availability", 0)]
