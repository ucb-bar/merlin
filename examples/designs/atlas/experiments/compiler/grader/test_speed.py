"""Scoring and transfer-admission regressions. These tests never launch Verilator."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import grade
import numpy as np
import pytest
import speed

from merlin.oot.engines import Outcome
from merlin.oot.grading.run import RunReport
from merlin.verification.design_reference import scaled_fp8


def report(cycles, *, fidelity="cycle-accurate", seed=1, passed=True):
    row = Outcome(grade.MAPPING, "matmul", {"m": 32, "n": 32, "k": 32}, passed, cycles=cycles)
    row.profile = {"operands_sha256": "same operands", "guarded_golden_sha256": "same golden"}
    return RunReport("verilator-atlas", seed, results=[row], engine_build={"pinned": True}, fidelity=fidelity)


def test_confirm_uses_unrounded_paired_cycles_and_requires_correct_outputs():
    candidate = report(10_000)
    rounded = speed.comparison(candidate, report(10_199), confirm=True)
    assert rounded["metrics"]["speedup"] == 1.02 and not rounded["passed"]
    assert speed.comparison(candidate, report(10_200), confirm=True)["passed"]
    wrong = speed.comparison(report(1, passed=False), report(10_200), confirm=True)
    assert not wrong["passed"] and wrong["metrics"]["speedup"] is None


def test_private_gain_cannot_mask_a_public_regression():
    candidate, baseline = report(101), report(100)
    for run, cycles in ((candidate, 50), (baseline, 100)):
        private = report(cycles).results[0]
        private.program += "/held-out"
        run.results.append(private)
    result = speed.comparison(candidate, baseline, confirm=True)
    assert result["metrics"]["speedup"] > 1.02 and not result["passed"]


def test_confirmation_grades_the_same_image_on_both_inputs(monkeypatch, tmp_path):
    calls = []
    choice = SimpleNamespace(engine=SimpleNamespace(name="verilator-atlas", fidelity="cycle-accurate"),
                             engine_build={"pinned": True}, choice={})

    def compile_image(design, repo):
        calls.append(("compile", repo))
        return b"checked image"

    def measure(design, image, choice, tools, seed, directory):
        calls.append((directory.name, image, seed))
        return report(100).results[0]

    monkeypatch.setattr(grade, "compile_image", compile_image)
    monkeypatch.setattr(grade, "grade_image", lambda design, image, **kwargs: calls.append(("penguin", image)))
    monkeypatch.setattr(speed, "measure", measure)
    checked = speed.evaluate("compiler", None, choice, None, [0, 7], tmp_path / "candidate")
    assert calls == [("compile", "compiler"), ("penguin", b"checked image"),
                     ("public", b"checked image", 0), ("held-out", b"checked image", 7)]
    assert [r.program for r in checked.results] == [grade.MAPPING, f"{grade.MAPPING}/held-out"]


def test_functional_and_unpaired_results_cannot_supply_an_objective():
    for other in (report(100, fidelity="functional"), report(100, seed=2)):
        with pytest.raises(ValueError, match="same inputs and pinned RTL"):
            speed.comparison(report(1), other, confirm=False)
    unpinned = report(100)
    unpinned.engine_build = {"pinned": False}
    with pytest.raises(ValueError, match="same inputs and pinned RTL"):
        speed.comparison(unpinned, unpinned, confirm=True)
    for key in ("operands_sha256", "guarded_golden_sha256", "live_bytes", "resident_bytes", "readback_bytes"):
        other = report(100)
        other.results[0].profile[key] = 4
        with pytest.raises(ValueError, match="same inputs and pinned RTL"):
            speed.comparison(report(100), other, confirm=False)
    for cycles in (None, 0):
        with pytest.raises(ValueError, match="positive RTL cycles"):
            speed.comparison(report(cycles), report(100), confirm=True)


def test_repeated_call_refreshes_only_live_spans_and_counts_the_wait_once(tmp_path):
    design = SimpleNamespace(software={"configuration": {"imem_bytes": 32}})
    inputs = b"\x11" * 4 + b"\x22" * 4
    args = (tmp_path, design, bytes(4), 0, inputs + b"\xff" * 4, inputs + bytes(4), 8, 4)
    assert speed.write_frame(*args, [(4, 4)]) == 4
    text = (tmp_path / "case.h").read_text()
    assert "#define CALLS 2" in text and "{1,1,0}" in text
    assert "{0x11111111,0xdddddddd,0xffffffff}" in text and "{0x22222222}" in text
    for invalid in ([(0, 4), (0, 4)], [(4, 8)], [(1, 4)]):
        with pytest.raises(ValueError, match="input spans"):
            speed.write_frame(*args, invalid)

    first = "atlas-setup cycles=90\natlas-call stage=20 upload=5 launch_wait=30 readback=4\n"
    both = first + "atlas-call stage=10 upload=5 launch_wait=30 readback=4\n"
    assert speed.phases(both, 49, repeated=True) == {
        "setup": 90, "first_call": 59, "stage": 10, "upload": 5, "launch_wait": 30, "readback": 4}
    assert speed.phases(first, 30, repeated=False)["first_call"] == 59
    for log, cycles in ((first, 49), (both, 79), (both, 198)):
        with pytest.raises(ValueError, match="inconsistent"):
            speed.phases(log, cycles, repeated=True)


def test_linked_call_counts_host_work_and_cannot_stage_the_intermediate(tmp_path):
    design = SimpleNamespace(software={"configuration": {"imem_bytes": 32}})
    inputs = b"\x11" * 4 + b"\x22" * 4
    args = (tmp_path, design, bytes(4), 0, inputs + b"\xff" * 4, inputs + bytes(4), 8, 4)
    speed.write_frame(*args, [(0, 8)], more=True)
    assert speed.write_frame(*args, [(0, 4)], produced=[(4, 4)]) == 4
    header = (tmp_path / "case.h").read_text()
    assert "second_initial[] __attribute__((aligned(64))) = {0xeeeeeeee,0xffffffff,0xffffffff}" in header
    assert "second_live[] __attribute__((aligned(64))) = {0x11111111}" in header
    calls = "atlas-setup cycles=90\n" + "atlas-call stage=20 upload=5 launch_wait=30 readback=4\n" * 2
    host = "atlas-host forward=71 pack=13\n"
    result = speed.phases(calls + host, 202, repeated=False, linked=True)
    assert (result["forward"], result["pack"]) == (71, 13)
    assert len(result["calls"]) == 2
    for log, cycles in ((calls, 118), (calls + host, 118), (calls + host * 2, 202), (calls + host, 292)):
        with pytest.raises(ValueError, match="inconsistent"):
            speed.phases(log, cycles, repeated=False, linked=True)


@pytest.mark.parametrize(("flag", "rule"), [("FIXED_EXPONENT=-8", -8), ("NEVER_CLIP=0", "reference"),
                                           ("NEVER_CLIP=1", "never_clip")])
def test_live_attention_packing_matches_independent_golden(tmp_path, flag, rule):
    """Tail padding, tie rounding, noncontiguous order and PV scale must all match."""
    if not (cc := shutil.which("cc")):
        pytest.skip("requires a host C compiler")
    source = tmp_path / "probe.c"
    source.write_text("""
        #include <math.h>
        #include <stdint.h>
        #include <stdio.h>
        #include <string.h>
        enum { ROWS=2, COLS=5, TILE=4, TILES_PER_ROW=2, TEMPORARY_BYTES=64,
               VALUE_EXPONENT=-4, SCALE_POSITION=8 };
        static uint32_t frame[16];
        static const unsigned positions[] = {4, 0};
        #include "attention.h"
        float __real_expf(float x) { return expf(x); }
        int main(void) {
            if (!fread(frame, sizeof(frame), 1, stdin)) return 1;
            unpack(frame);
            if (!fwrite(scores, sizeof(scores), 1, stdout)) return 1;
            memset(frame, 255, sizeof(frame));
            if (!fread(probabilities, sizeof(probabilities), 1, stdin) || !pack()) return 1;
            return fwrite(frame, sizeof(frame), 1, stdout) != 1;
        }
    """)
    probe = tmp_path / "probe"
    subprocess.run([cc, "-O2", "-I", speed.HOST.parent, f"-D{flag}", source, "-lm", "-o", probe], check=True)
    scores = np.arange(-16, 16, dtype="<f4").reshape(2, 4, 4)
    raw = (scores.view("<u4") >> 16).astype("<u2").reshape(2, 4, 2, 2).transpose(0, 2, 1, 3)
    values = np.array([[0, -0., .9375, 1 / 30, 2**-15], [2**-14, .53125, .59375, .375, .125]], dtype="<f4")
    codes, (shift,) = scaled_fp8(values, 448, rule=rule)
    tiles = np.pad(codes, ((0, 2), (0, 3))).reshape(4, 2, 4).transpose(1, 0, 2)
    expected = scores.transpose(1, 0, 2).reshape(4, 8)[:2, :5].tobytes()
    expected += tiles[::-1].tobytes() + np.full(16, (127 + shift - 4) << 7, dtype="<u2").tobytes()
    assert subprocess.check_output([probe], input=raw.tobytes() + values.tobytes()) == expected


def test_soc_score_uses_only_paired_probes_and_preserves_the_qualification_gate(tmp_path, monkeypatch):
    from placed import confirm_gain

    choice = SimpleNamespace(engine=SimpleNamespace(name="verilator-atlas", fidelity="cycle-accurate"),
                             engine_build={"pinned": True}, choice={})
    monkeypatch.setattr(speed.engines, "select", lambda *args, **kwargs: choice)
    monkeypatch.setattr(speed.Tools, "find", lambda **kwargs: None)
    cases = {"fused": {"soc_probe": True, "resident_inputs": [1, 2]},
             "scaled": {"soc_probe": True, "resident_inputs": []}, "control": {}}

    def measure(design, choice, tools, name, directory, receipt, resident, *, timeout):
        assert resident == cases[name]["resident_inputs"]
        row = report(receipt["cycles"]).results[0]
        row.program = name
        row.profile.update(host={"launch_wait": 40}, image_bytes=4, live_bytes=8, readback_bytes=12,
                           resident_bytes=4 * len(resident))
        return row

    def checked(a, b):
        return {"panel_sha256": "panel", "passed": True, "checks": [], "summary": "", "metrics": {},
                "cases": {k: {"cycles": t, "launches": 1, "profile": {"dma_loads": 3, "dma_stores": 2, "dma_waits": 5}}
                          for k, t in zip(cases, (a, b, 1), strict=True)}}

    monkeypatch.setattr(speed, "measure_placed", measure)
    design = SimpleNamespace(name="atlas")
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    baseline, candidate = checked(100, 100), checked(50, 101)
    speed.placed_panel(design, cases, tmp_path / "new", candidate, seed=42, baseline=(tmp_path / "old", baseline))
    metrics = candidate["metrics"]
    assert metrics["speedup"] == pytest.approx((2 * 100 / 101)**.5)
    assert metrics["cycles_by_program"] == {"fused": 50, "scaled": 101}
    assert metrics["profile_by_program"]["fused"]["bytes"]["resident_bytes"] == 8
    assert metrics["profile_by_program"]["fused"]["commands"] == {"dma_loads": 3, "dma_stores": 2, "dma_waits": 5}
    confirm_gain(candidate, baseline)
    assert not candidate["passed"]  # One program regressed.
    with pytest.raises(ValueError, match="unpaired"):
        speed.placed_panel(design, cases, tmp_path, candidate, seed=42, baseline=(tmp_path, baseline), unpinned=True)


def test_linked_workload_has_one_timer_but_two_launches(tmp_path, monkeypatch):
    choice = SimpleNamespace(engine=SimpleNamespace(name="verilator-atlas", fidelity="cycle-accurate"),
                             engine_build={"pinned": True}, choice={})
    monkeypatch.setattr(speed.engines, "select", lambda *args, **kwargs: choice)
    monkeypatch.setattr(speed.Tools, "find", lambda **kwargs: None)
    cases = {"qk": {"score_group": "head", "host": {"next": "pv"}}, "pv": {"score_group": "head"}}
    row = report(230).results[0]
    row.program = "head"
    row.profile.update(host={"calls": [{}, {}], "forward": 100, "pack": 30}, handoff_read_bytes=20)
    monkeypatch.setattr(speed, "measure_attention", lambda *args: row)
    receipt = {"launches": 1, "profile": {"dma_loads": 2, "dma_stores": 1, "dma_waits": 3}}
    result = {"panel_sha256": "panel", "passed": True, "checks": [], "summary": "", "cases": dict.fromkeys(cases, receipt)}
    design = SimpleNamespace(name="atlas")
    speed.placed_panel(design, cases, tmp_path, result, seed=1, workload=True)
    metrics = result["metrics"]
    assert metrics["linked_heads"] == {"head": ["qk", "pv"]}
    assert metrics["cycles_by_program"] == {"head": 230}
    assert metrics["launches_by_case"] == {"head": 2}
    profile = metrics["profile_by_program"]["head"]
    assert profile["bytes"]["handoff_read_bytes"] == 20
    assert profile["commands"] == {"dma_loads": 4, "dma_stores": 2, "dma_waits": 6}
    cases["pv"]["score_group"] = "another"
    with pytest.raises(ValueError, match="invalid linked"):
        speed.placed_panel(design, cases, tmp_path, result, seed=1, workload=True)


def test_placed_speed_scores_each_graph_once_and_keeps_all_gates():
    from placed import confirm_gain

    from merlin.oot.grading.image_panel import _speedup

    entries = {"control": {}, "qk": {"score_group": "attention"}, "pv": {"score_group": "attention"},
               "mlp": {"score_group": "mlp"}}
    cases = dict.fromkeys(entries, (None, "bundle", "test"))

    def report(cycles):
        timings = dict(zip(entries, cycles, strict=True))
        return {"passed": True, "checks": [], "summary": "", "cases": {name: {"profile": {}} for name in entries},
                "panel_sha256": "inputs", "checker_sha256": "check",
                "runner_sha256": "model", "metrics": {"timing_scope": "device", "interlocked": False,
                 "cycles": sum(cycles), "cycles_by_case": timings, "profile_by_program": {name: {} for name in entries}}}

    baseline = report((100, 90, 10, 100))
    for cycles, expected, confirmed in [((1, 90, 10, 100), 1, False),
                                         ((100, 25, 25, 100), 2**.5, True),
                                         ((100, 25, 25, 110), (2 * 100 / 110)**.5, False)]:
        candidate = report(cycles)
        metrics = candidate["metrics"]
        metrics["speedup"] = _speedup(baseline, candidate, cases, entries)
        assert metrics["speedup"] == pytest.approx(expected)
        assert metrics["total_cycles"] == sum(cycles[1:])
        assert metrics["cycles"] == round(((cycles[1] + cycles[2]) * cycles[3])**.5, 3)
        assert metrics["cycles_by_program"] == {"attention": cycles[1] + cycles[2], "mlp": cycles[3]}
        assert set(metrics["profile_by_program"]["attention"]) == {"qk", "pv"}
        confirm_gain(candidate, baseline)
        assert candidate["passed"] is confirmed
    # The two sides of attention count together. An unrelated control has no timing vote.
    for pv, passed in [(75, True), (76, False)]:
        candidate = report((100, 25, 25, 100))
        candidate["metrics"]["speedup"] = _speedup(baseline, candidate, cases, entries)
        for row, times in ((baseline, (1, 90, 10, 100)), (candidate, (100, 25, pv, 100))):
            for case, cycles in zip(row["cases"].values(), times, strict=True):
                case["profile"]["rtl_cycles"] = cycles
        confirm_gain(candidate, baseline)
        assert candidate["metrics"]["rtl_speedup_by_program"] == {"attention": 100 / (25 + pv), "mlp": 1}
        assert candidate["passed"] is passed
    candidate["passed"] = False
    assert _speedup(baseline, candidate, cases, entries) is None
    bad = report((100, 90, 10, 0))
    with pytest.raises(ValueError, match="positive timings"):
        _speedup(baseline, bad, cases, entries)
    del bad["metrics"]["cycles_by_case"]["mlp"]
    with pytest.raises(ValueError, match="positive timings"):
        _speedup(bad, baseline, cases, entries)
    for field in ("panel_sha256", "runner_sha256", "checker_sha256"):
        with pytest.raises(ValueError, match=field):
            _speedup({**baseline, field: "other"}, baseline, cases, entries)
    for ticks, expected in [(10_199, False), (10_200, True)]:
        prior = report((1, ticks - 10, 10, ticks))
        candidate = report((1, 9_990, 10, 10_000))
        candidate["metrics"]["speedup"] = _speedup(prior, candidate, cases, entries)
        confirm_gain(candidate, prior)
        assert candidate["passed"] is expected


def test_placement_score_freezes_the_baseline_choice():
    from merlin.oot.grading.image_panel import _speedup

    def record(first, second):
        return {"passed": True, "panel_sha256": "inputs", "checker_sha256": "check", "runner_sha256": "model",
                "metrics": {"interlocked": False, "timing_scope": "device", "profile_by_program": {},
                            "cycles_by_case": {"split": first, "fused": second}, "cycles": first + second}}

    cases = dict.fromkeys(("split", "fused"), (None, "bundle", "test"))
    candidate = record(10, 60)
    assert _speedup(record(70, 45), candidate, cases, {name: {} for name in cases}) == pytest.approx(.75)
    assert candidate["metrics"]["scored_programs"] == {"fused": ["fused"]}


def test_wait_profile_counts_dynamic_occurrences_only(tmp_path):
    from placed import dma_wait_cycles

    trace = tmp_path / "trace.log"
    trace.write_text("C=\t4\nL\t0\t0\t12: dma.wait ch0\nS\t0\t0\twait\nC\t7\nE\t0\t0\twait\n"
                     "L\t1\t0\t13: vload\nS\t1\t0\twait\nC\t5\nE\t1\t0\twait\n"
                     "L\t2\t0\t12: dma.wait ch0\nS\t2\t0\twait\nC\t2\nE\t2\t0\twait\n")
    assert dma_wait_cycles(trace) == 9
    trace.write_text(trace.read_text().rsplit("E", 1)[0])
    with pytest.raises(ValueError, match="incomplete DMA wait trace"):
        dma_wait_cycles(trace)


def test_timing_profile_counts_repeated_beats_in_partial_reads():
    design = grade.load_design(Path(__file__).resolve().parents[3] / "spec")
    beat = design.configuration["constants"]["DMA_BEAT_BYTES"]

    def transfer(name, start, size):
        return {"name": name, "operands": {"host_address_register": {"value": start},
                                           "size_register": {"value": size}}}

    events = [transfer("DMA_LOAD_ANY", 0, 2 * beat), transfer("DMA_LOAD_ANY", beat, 2 * beat),
              transfer("DMA_STORE_ANY", 3 * beat, beat)]
    profile = grade.transfers(design, events, 0, 4 * beat, track_reads=True)
    assert profile["dma_read_bytes"] == 4 * beat and profile["dma_reread_bytes"] == beat
    assert profile["dma_write_bytes"] == beat
    assert profile["dma_loads"] == 2 and profile["dma_stores"] == 1
    split = [transfer("DMA_LOAD_ANY", addr, beat) for addr in (0, beat)]
    assert grade.transfers(design, split, 0, 2 * beat)["dma_loads"] == 2
    assert grade.transfers(design, events[:1], 0, 2 * beat)["dma_loads"] == 1
    output = [{"address": 3 * beat, "bytes": beat}]
    assert grade.transfers(design, events, 0, 4 * beat, outputs=output)["dma_write_bytes"] == beat
    for extra in (events[-1], transfer("DMA_LOAD_ANY", 3 * beat, beat), transfer("DMA_STORE_ANY", 0, beat)):
        with pytest.raises(ValueError, match="DRAM handoff"):
            grade.transfers(design, [*events, extra], 0, 4 * beat, outputs=output)
    with pytest.raises(ValueError, match="outside"):
        grade.transfers(design, events, 0, 3 * beat, track_reads=True)


@pytest.fixture
def standalone_panel(tmp_path, monkeypatch):
    import json

    import placed

    cache = tmp_path / "original" / "tests"
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "run.json").write_text(json.dumps({"codex": {"deny_read": ["grader", str(cache)]}}))
    panel = kit / "panel.json"
    panel.write_text('{"cases": {}, "seed": 42}')
    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "other"))
    monkeypatch.setattr(placed, "ROOT", kit)
    monkeypatch.setattr(placed.declarations, "option", lambda *_: SimpleNamespace(locate=lambda _: panel))
    monkeypatch.setattr(grade, "load_design", lambda _: None)

    def grade_panel(*args, deny, **kwargs):
        assert set(deny) == {kit / "grader", cache}
        return {"passed": True, "panel_sha256": "inputs", "cases": {}, "metrics": {"speedup": 2.0},
                "summary": "exact", "checks": []}

    monkeypatch.setattr(placed.image_panel, "grade", grade_panel)
    return panel


def test_standalone_grading_protects_the_original_cache(tmp_path, standalone_panel):
    import placed

    assert placed.evaluate(None, standalone_panel, tmp_path)["passed"]


def test_failed_soc_replay_cannot_report_a_functional_speedup(tmp_path, standalone_panel, monkeypatch):
    import placed

    def failed_replay(*args, **kwargs):
        raise ValueError("bad guard word")

    monkeypatch.setattr(speed, "placed_panel", failed_replay)
    result = placed.evaluate(None, standalone_panel, tmp_path, soc=True)
    assert not result["passed"] and result["metrics"]["speedup"] is None
    assert result["checks"][-1] == {"name": "soc", "passed": False, "detail": "bad guard word"}


def test_serial_region_costs_require_the_same_checked_image_at_each_cut():
    from placed import _cover_identity, _qualified_costs

    from merlin.compiler.placement.ordered_eqsat import chain_graph

    stages = ["product", "bias", "relu"]
    rows = {}
    for key, ops in {"p": [0], "b": [1], "r": [2], "pb": [0, 1]}.items():
        sites = [stages[i] for i in ops]
        ty = ["tensor<32x32xbf16>"]
        rows[key] = {"id": key, "ops": ops, "unit": "atlas", "sites": sites,
                     "inputs": [f"x{ops[0]}"], "outputs": [f"x{ops[-1]+1}"],
                     "signature": {"execution": "ordered", "parameters": {"stages": sites},
                                   "input_types": ty, "output_types": ty}}
    graph = chain_graph(stages, rows.values())
    options = {"separate": ["p", "b", "r"], "pair": ["r", "pb"]}
    choices = {frozenset(ids): (name, None) for name, ids in options.items()}

    def receipt(ids):
        regions = [{"trial_sha256": str(list(rows).index(i)) * 64, "context_sha256": "a" * 64,
                    "passed": True, "cycles": 10, "launches": 1, **rows[i]["signature"]["parameters"]}
                   for i in ids]
        return {"regions": regions, "passed": True, "logical_regions": len(ids), "launches": len(ids),
                "cycles": 10 * len(ids)}

    receipts = {"separate": receipt(["p", "b", "r"]), "pair": receipt(["pb", "r"])}
    evidence, checked = _qualified_costs(graph, options, choices, rows, receipts)
    assert checked["proposal"] == "pair" and checked["bounds"]["pair"]["cycles"] == [20, 20]
    assert evidence["region_cycles"] == dict.fromkeys(rows, 10)
    changed = receipt(["p", "b", "r"])
    changed["regions"][0]["cycles"] += 5
    changed["regions"][2]["cycles"] -= 5
    assert _cover_identity(changed) != _cover_identity(receipts["separate"])
    # An image shared by two logical regions has no independent cost for either one.
    grouped = {**receipt(["pb"]), "logical_regions": 2}
    assert not _cover_identity(grouped)
    assert _qualified_costs(graph, options, choices, rows, dict(receipts, pair=grouped)) == ({}, None)
    for change in ({"trial_sha256": None}, {"trial_sha256": "b" * 64}, {"context_sha256": "c" * 64},
                   {"cycles": 11}, {"stages": ["bias"]}, {"launches": 2}, {"passed": False}):
        pair = receipt(["pb", "r"])
        pair["regions"][-1].update(change)
        pair["cycles"] = sum(r["cycles"] for r in pair["regions"])
        assert _qualified_costs(graph, options, choices, rows, dict(receipts, pair=pair)) == ({}, None)
