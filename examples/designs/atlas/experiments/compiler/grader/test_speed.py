"""Scoring and transfer-admission regressions. These tests never launch Verilator."""

from pathlib import Path
from types import SimpleNamespace

import grade
import pytest
import speed

from merlin.oot.engines import Outcome
from merlin.oot.grading.run import RunReport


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
    cold = "atlas-observe begin=7 end=27 cycles=20 retired=9 reason=2\n"
    warm = "atlas-observe begin=67 end=84 cycles=17 retired=8 reason=2\n"
    observed = speed.phases(both + cold + warm, 49, repeated=True)
    assert observed["active_cycles"] == 17 < observed["launch_wait"]
    for bad in ("", warm + warm, cold, warm.replace("84", "85"), warm.replace("retired=8", "retired=0"),
                warm.replace("reason=2", "reason=1"), warm.replace("84 cycles=17", "98 cycles=31")):
        with pytest.raises(ValueError, match="activity trace"):
            speed.phases(both + cold + bad, 49, repeated=True)
    for log, cycles in ((first, 49), (both, 79), (both, 198)):
        with pytest.raises(ValueError, match="inconsistent"):
            speed.phases(log, cycles, repeated=True)
    trace = "".join(f"atlas-observe begin={i} end={i+9} cycles=9 retired=8 reason=2\n" for i in range(0, 40, 10))
    assert speed.phases(both + trace, 49, repeated=True, launches=2)["active_cycles"] == 18
    with pytest.raises(ValueError, match="activity trace"):
        speed.phases(both + cold + warm, 49, repeated=True, launches=2)


def test_packed_plan_reuses_only_unchanged_ports_and_checks_all_readbacks(tmp_path):
    design = SimpleNamespace(software={"configuration": {"imem_bytes": 32, "vmem_line_bytes": 4}})
    slots = [{"address": grade.A_BASE + 4 * i, "bytes": 4} for i in range(4)]
    image = SimpleNamespace(code=bytes(4), abi={"inputs": slots[:3], "outputs": slots[3:]})
    plan = [SimpleNamespace(inputs=(0, 1, 2 + i), outputs=(i,)) for i in range(2)]
    for i in range(2):
        path = tmp_path / str(i)
        path.mkdir()
        # The third input has equal bytes but different SSA identities. Both occupy the same slot.
        data = b"\x5a" * 4 + b"\x11" * 4 + b"\x22" * 4 + b"\x33" * 4 + bytes([4 + i]) * 4 + b"\x5a" * 4
        (path / "program.bin").write_bytes(image.code)
        (path / "expected.bin").write_bytes(data)
        (path / "final.bin").write_bytes(data)
    traffic = speed.write_plan(tmp_path, design, plan, [image, image], [1, 2, 3])
    # The first shared input is loaded once. Only the second may stay across invocations.
    assert traffic == {"live_bytes": 12, "resident_bytes": 4, "readback_bytes": 8}
    assert "{0x4040404,0x5050505}" in (tmp_path / "case.h").read_text()
    with pytest.raises(ValueError, match="ordered outputs"):
        speed.write_plan(tmp_path, design, plan[::-1], [image, image], [])
    with pytest.raises(ValueError, match="resident inputs"):
        speed.write_plan(tmp_path, design, plan, [image, image], [4])
    plan[1].inputs = (0, 1, 2)
    changed = data.replace(b"\x11", b"\x88")
    (path / "expected.bin").write_bytes(changed)
    with pytest.raises(ValueError, match="unverified launch"):
        speed.write_plan(tmp_path, design, plan, [image, image], [])
    (path / "final.bin").write_bytes(changed)
    with pytest.raises(ValueError, match="shared input changed"):
        speed.write_plan(tmp_path, design, plan, [image, image], [])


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
        profile = {"dma_loads": 3, "dma_stores": 2, "dma_waits": 5, "dma_read_bytes": 8192,
                   "vloads": 6, "vstores": 2,
                   "launches": 1, "logical_dispatches": 3, "useful_macs": 28000, "issued_macs": 32768}
        return {"panel_sha256": "panel", "passed": True, "checks": [], "summary": "", "metrics": {},
                "cases": {k: {"cycles": t, "launches": 1, "profile": profile}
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
    assert metrics["profile_by_program"]["fused"]["bytes"]["dma_read_bytes"] == 8192
    assert metrics["profile_by_program"]["fused"]["work"] == {
        "launches": 1, "logical_dispatches": 3, "useful_macs": 28000, "issued_macs": 32768}
    assert metrics["profile_by_program"]["fused"]["commands"] == {"dma_loads": 3, "dma_stores": 2, "dma_waits": 5}
    confirm_gain(candidate, baseline)
    assert not candidate["passed"]  # One program regressed.
    with pytest.raises(ValueError, match="unpaired"):
        speed.placed_panel(design, cases, tmp_path, candidate, seed=42, baseline=(tmp_path, baseline), unpinned=True)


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
