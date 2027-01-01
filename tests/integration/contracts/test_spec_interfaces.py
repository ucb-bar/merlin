"""The same generator exercises the declared products, lane operations and static moves."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import ReservedBitsError, decode_payload
from merlin.contracts.isa.transitions import Controllers
from merlin.contracts.numerics.elementwise import reference_table
from merlin.testgen.qualification.suite import generate

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_declared_interfaces_and_guards(target, tmp_path):
    design = load_design(DESIGNS / target / "spec")
    report = generate(design, tmp_path / "run")
    cases = report["cases"]
    expected = set(design.software["mappings"]) | set(design.software.get("elementwise_mappings", {}))
    expected.update(design.software.get("move_mappings", {}))
    assert {r["mapping"] for r in cases if "producer" not in r} == expected
    missing = {}
    for name, mapping in design.software.get("elementwise_mappings", {}).items():
        rule = design.numerics["elementwise"][mapping["semantics"]]
        if rule["rounding"] == "table":
            try:
                reference_table(rule)
            except ValueError as error:
                assert str(error).startswith(f"missing unary reference {rule['sha256']}")
                missing[name] = str(error)
    assert {r["mapping"]: r["reason"] for r in cases if r["status"] == "blocked"} == missing
    assert report["counts"]["evaluated"] == len(cases) - len(missing)
    assert all(r["status"] == "checked" and r["rejected"] for r in report["encodings"].values()
               if len(r["samples"]) > 2)
    assert all(r["status"] == "checked" for r in report["encodings"].values())
    assert report["guards"] and all(r["status"] == "matched" for r in report["guards"])
    assert report["padding"]["rejected"] > 0 and not report["padding"]["unclassified"]
    expected = {"DMA_WAIT_ANY"} if target == "atlas" else {"LOOP_WS", "LOOP_CONV_WS"}
    assert set(report["controllers"]) == expected
    if target != "atlas":
        assert report["padding"]["sentinels"] == 6
    for record in report["controllers"].values():
        assert record["status"] == "checked"
        machine = Controllers(design.isa)
        for event in record["events"]:
            assert event["transition"] == machine.issue_word(
                event["step"], event["word"], registers=event["registers"], scalar=dict(event["scalar"]))
    if target == "atlas":
        events = report["controllers"]["DMA_WAIT_ANY"]["events"]
        assert [(t["channel"], t["issues"]) for e in events if (t := e["transition"])["action"] == "complete"] == [
            (0, [0]), (1, [4]), (0, [2]), (0, [9]), (0, [11]), (0, []), (1, [6])]
        config = next(e for e in events if e["transition"]["action"] == "configure")
        with pytest.raises(ValueError, match="missing register value"):
            Controllers(design.isa).issue_word(0, config["word"])
        assert ("pack_fp8", "gather") in {(r.get("producer"), r["mapping"]) for r in cases}
    if target == "mx_gemmini":
        events = report["controllers"]["LOOP_WS"]["events"]
        launches = [e["transition"] for e in events if e["transition"]["action"] == "launch"]
        assert [r["slot"] for r in launches] == [0, 1, 0, 1]
        prior, reused = launches[1], launches[3]
        scale, stride = "LOOP_WS_CONFIG_SCALES.a", "LOOP_WS_CONFIG_SCALE_STRIDES.a_stride"
        assert prior["values"][scale] and reused["values"][scale] == 0
        assert reused["writers"][scale] is None
        assert reused["writers"][stride] == prior["writers"][stride] is not None
        other = replace(design, **{k: {**getattr(design, k), "target": "unit"}
                                   for k in ("software", "numerics", "isa", "application", "configuration")})
        renamed = generate(other, tmp_path / "other")
        assert renamed["controllers"] == report["controllers"]
        assert renamed["padding"] == report["padding"]
        assert [r["words_sha256"] for r in cases] == [r["words_sha256"] for r in renamed["cases"]]


@pytest.mark.parametrize("target, form, register, bit", [
    ("gemmini", "CONFIG.load", "rs1", 13),
    ("mx_gemmini", "MVIN.mvin", "rs2", 15),
])
def test_simulator_sensitive_bits_are_reserved(target, form, register, bit):
    from merlin.testgen.qualification.suite import encodings

    isa = load_design(DESIGNS / target / "spec").isa
    mode = next(m for m in isa["instructions"] if m["id"] == form.split(".")[0])
    payload = dict(encodings(isa))[form]["samples"][0]["registers"]
    assert decode_payload(mode, payload)[0] == form.split(".")[1]
    with pytest.raises(ReservedBitsError):
        decode_payload(mode, {**payload, register: payload[register] | 1 << bit})


def test_unavailable_unary_data_blocks_only_its_consumers(tmp_path, monkeypatch):
    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(tmp_path / "empty"))
    design = load_design(DESIGNS / "atlas/spec")
    monkeypatch.setattr("merlin.contracts.authored._DESIGNS", tmp_path)
    report = generate(design, tmp_path / "run")
    required = {name for name, mapping in design.software["elementwise_mappings"].items()
                if design.numerics["elementwise"][mapping["semantics"]]["rounding"] == "table"}
    blocked = [row for row in report["cases"] if row["status"] == "blocked"]
    assert required and {row["mapping"] for row in blocked} == required
    assert all("missing unary reference" in row["reason"] for row in blocked)
    assert report["counts"]["evaluated"] + len(required) == len(report["cases"])


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_HOST_PROBES"), reason="set MERLIN_TEST_HOST_PROBES=1 once the RISC-V toolchain and the spike and spike-mx engines of examples/designs/*/sims are installed")
@pytest.mark.parametrize("target, engine, count, seed", [
    ("gemmini", "spike", 19, 1),
    ("mx_gemmini", "spike-mx", 24, 48),
])
def test_host_command_and_omission_pairs(tmp_path, target, engine, count, seed):
    design = DESIGNS / target
    out = tmp_path / "qualification"
    result = generate(load_design(design / "spec"), out, seed=seed, engine=engine,
                      sims=design / "sims", check_omissions=True)
    pending = {"COMPUTE_PRELOADED.compute_preloaded", "COMPUTE_ACCUMULATE.compute_accumulate",
               "STORE_SPAD.store_spad"} if target == "mx_gemmini" else set()
    assert result["commands"]["execution"] == {"matched": count, **({"unmeasured": 3} if pending else {})}
    assert result["commands"]["omissions"] == {"matched": count, **({"blocked": 3} if pending else {})}
    probes = json.loads((out / "commands/streams.json").read_text())
    assert probes["engine_build"]["pinned"] and len(probes["cases"]) == count + len(pending)
    assert {p["form"] for p in probes["cases"] if p["device"] == "unmeasured"} == pending
    obligations = json.loads((out / "obligations.json").read_text())
    for probe in probes["cases"]:
        if probe["form"] in pending:
            assert probe["prediction"] == probe["omission"] == "blocked"
            assert "prediction" in obligations["forms"][probe["form"]]["gaps"]
            continue
        assert probe["canonical"]["elf_sha256"] != probe["omitted"]["elf_sha256"]
        witness = probe["attempts"][probe["selected"]]["witness"]
        assert witness["expected"] != witness["without_step"]
        assert obligations["forms"][probe["form"]]["status"]["omission"] == "matched"
