import json

import pytest

from merlin.agent import specialists, telemetry
from merlin.agent.config import ConfigError
from merlin.oot.grading.measurement import FIRST_PROTOCOL, WARM_PROTOCOL


def test_named_modules_are_distinct():
    goal = {"goal": "Improve nonlinear readout", "measures": ["activation-speed"]}
    names, _, measures = specialists.resolve({"vector-unit": goal})
    assert names == ("vector-unit",) and measures == [["activation-speed"]]
    with pytest.raises(ConfigError, match="collides"):
        specialists.resolve({"vector-unit": goal, "vector_unit": goal})


def test_monitor_samples_exit_and_only_counts_integrated_scores(tmp_path):
    proposal = {
        "status": "accepted",
        "decided_at": 2,
        "combined": "tree",
        "scores": {"dense": 1.1},
    }
    proposals = {"a": proposal, "b": dict(proposal, status="rejected")}
    stage = {
        "name": "optimization",
        "generations": [{"team": {"proposals": proposals}}],
        "status": "done",
    }
    with telemetry.monitor(tmp_path, 60):
        (tmp_path / "stages.json").write_text(json.dumps({"stages": [stage]}))
    first, last = map(
        json.loads, (tmp_path / "utilization.jsonl").read_text().splitlines()
    )
    assert first["pid"] == last["pid"] and last["elapsed_s"] >= first["elapsed_s"]
    assert last["accepted"] == 1 and last["latest"]["commit"] == "tree"


def test_summary_weights_resumes_and_keeps_pending_out_of_promotions(tmp_path):
    (tmp_path / "stages.json").write_text(
        json.dumps({"status": "running", "stages": []})
    )
    worker = tmp_path / "stages/tuning/gen-0/arm-0"
    worker.mkdir(parents=True)
    (worker / "checkpoint").mkdir()
    (worker / "checkpoint/state.json").write_text(
        json.dumps({"rounds": [
            {"index": 0, "pending": True},
            {"index": 1, "tool_calls": {"merlin.schedule_verify": 2},
             "verdict": {"checks": [{"passed": False, "detail": "not run: no declared passes"}]}},
        ]})
    )
    with (tmp_path / "utilization.jsonl").open("w") as stream:
        for pid, elapsed, cpu in [(10, 0, 0), (10, 1, 2), (10, 2, 3), (20, 1, 0)]:
            row = {"pid": pid, "elapsed_s": elapsed, "cpu_s": cpu, "capacity": 2,
                   "held": elapsed, "queued": int(elapsed == 2)}
            stream.write(json.dumps(row) + "\n")
        stream.write('{"pid":')
    summary = telemetry.summarize(tmp_path)
    assert summary["cpu_fraction"] == 0.5
    assert summary["pool_samples"] == {"samples": 4, "idle": 1, "saturated": 1, "queued": 1}
    assert summary["attempts"][1]["tool_calls"] == {"merlin.schedule_verify": 2}
    assert summary["attempts"][1]["untested"] == 1
    assert summary["attempts"][0]["passed"] is None and summary["promotions"] == []


def test_summary_separates_partial_measurements_from_passing_scores(tmp_path):
    (tmp_path / "stages.json").write_text(json.dumps({"status": "running", "stages": []}))
    worker = tmp_path / "stages/tuning/gen-0/arm-0/checkpoint"
    worker.mkdir(parents=True)
    metrics = {"cycles": 50, "peak_percent": 20, "cycles_by_program": {"a": 50},
               "profile_by_program": {"a": {"execution": {"status": "reused"},
                                            "program_result": {"status": "proved", "reused": False}}}}
    measured = {"complete": {"passed": True, "metrics": metrics, "wall_seconds": 3},
                "partial": {"passed": False, "metrics": metrics}}
    record = {"index": 0, "verdict": {"measured": measured}}
    (worker / "state.json").write_text(json.dumps({"rounds": [record]}))
    rows = telemetry.summarize(tmp_path)["attempts"][0]["measured"]
    assert rows["complete"] == dict(passed=True, wall_s=3, timed=1, cycles=50, peak_percent=20,
                                    executions={"reused": 1}, proofs={"proved": 1})
    assert rows["partial"] == dict(passed=False, wall_s=None, timed=1, executions={"reused": 1}, proofs={"proved": 1})


def _continuation(run, cycles, *, engine="same"):
    root = run / "EL3" / "rep-0"
    grades = root / "stages" / "tuning" / "grades"
    grades.mkdir(parents=True)
    (run / "prep.json").write_text(
        json.dumps(
            {
                "file_sha256s": {},
                "bundle_sha256s": {},
                "phase_input_sha256s": {},
                "prompt_sha256s": {},
                "run_config_sha256": "config",
            }
        )
    )
    stage = {
        "name": "tuning",
        "seed": {"commit": "seed"},
        "commit": "result",
        "plan": {"case_tiers": [["dense"]], "objective": {"tier": "dense"}, "arms": 1},
        "select_seed": 1,
        "gates": ["check"],
        "seed_qualification_started_at": 2,
        "authoring_started_at": 5,
    }
    (root / "stages.json").write_text(
        json.dumps(
            {
                "status": "done",
                "continuation": True,
                "config_sha256": "config",
                "stages": [stage],
                "authoring_deadline": 185,
                "grading_deadline": 485,
            }
        )
    )
    (root / "utilization.jsonl").write_text(
        json.dumps(
            {
                "pid": 1,
                "capacity": 15,
                "elapsed_s": 3,
                "cpu_s": 10,
            }
        )
        + "\n"
    )
    worker = grades.parent / "gen-0/arm-0"
    attempt = worker / "rounds/000/author/attempt-0"
    attempt.mkdir(parents=True)
    (attempt / "argv.json").write_text(
        json.dumps(
            ["codex", "exec", "-m", "test", "-c", 'model_reasoning_effort="high"']
        )
    )
    (worker / "checkpoint").mkdir()
    (worker / "checkpoint/state.json").write_text(
        json.dumps(
            {
                "rounds": [
                    {
                        "index": 0,
                        "helper_threads": 1,
                        "tool_calls": {"spawn_agent": 1},
                        "usage_complete": False,
                    }
                ]
            }
        )
    )
    for commit, count in (("seed", 100), ("result", cycles)):
        metrics = {
            "engine_build": {"pinned": True, "sha256": {"model": engine}},
            "engine": "runner",
            "fidelity": "cycle-approx",
            "cycles_by_program": {"a": count},
            "invocation_protocol": FIRST_PROTOCOL,
            "workload_sha256": "b" * 64,
            "paired_timing_count": 1,
            "qualified_baseline_sha256": "baseline",
            "baseline_cycles_by_program": {"a": 500},
        }
        (grades / f"{commit}.json").write_text(
            json.dumps(
                {
                    "passed": True,
                    "checks": [{"name": "check/a", "passed": True}],
                    "measured": {"dense": {"passed": True, "metrics": metrics}},
                }
            )
        )
    return root


def test_compare_continuations_uses_seed_and_independent_grades(tmp_path):
    a = _continuation(tmp_path / "a", 50)
    b = _continuation(tmp_path / "b", 100)
    result = telemetry.compare_continuations([a, b])
    assert result["protocol"]["authoring_s"] == 180
    assert [row["speedup_over_seed"]["dense"]["a"] for row in result["results"]] == [
        2,
        1,
    ]
    row = result["results"][0]
    assert row["first_promotion_s"] is None
    assert row["seed_qualification_s"] == 3
    assert row["telemetry"]["tool_calls"]["spawn_agent"] == 1
    assert not row["telemetry"]["usage_complete"]
    with pytest.raises(ValueError, match="distinct"):
        telemetry.compare_continuations([a, a])
    with pytest.raises(ValueError, match="mismatched study controls: measurements"):
        telemetry.compare_continuations(
            [a, _continuation(tmp_path / "c", 50, engine="other")]
        )
    with pytest.raises(ValueError, match="incomplete timing"):
        telemetry.compare_continuations([a, _continuation(tmp_path / "d", None)])


def test_compare_continuations_binds_source_and_evaluation(tmp_path):
    a, b = [_continuation(tmp_path / key / "out/study", 20) for key in ("a", "b")]
    for key in ("a", "b"):
        (tmp_path / key / "files.sha256").write_text(key)
    with pytest.raises(ValueError, match="mismatched study controls: sources"):
        telemetry.compare_continuations([a, b])
    (tmp_path / "b/files.sha256").write_text("a")
    assert telemetry.compare_continuations([a, b])["protocol"]["sources"]
    path = b / "stages.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"evaluation": {"tiers": ["new"]}}))
    with pytest.raises(ValueError, match="mismatched study controls: evaluation"):
        telemetry.compare_continuations([a, b])


def test_coordination_pilots_share_evaluator_and_aggregate_budget():
    from pathlib import Path

    from merlin.agent.config import read_settings

    directory = (
        Path(__file__).resolve().parents[3]
        / "examples/experiments"
    )
    modes = {"solo": (1, 0), "delegated": (1, 2), "specialists": (2, 0)}
    controls = []
    for name, (authors, helpers) in modes.items():
        config = read_settings(directory / f"pilots/coordination-{name}.yaml")
        run = config["run"]
        (stage,) = run["stages"]
        assert config["qualify_seed_before_authoring"] and stage["grade_seed"]
        assert stage["objective"]["metric"] == "peak_percent"
        assert {tier["name"] for tier in run["grader"]["tiers"]} == set(stage["tiers"])
        assert all("--qualified-baseline-env" not in tier["argv"] for tier in run["grader"]["tiers"])
        assert stage.get("arms", 1) == authors and run["codex"]["helpers"] == helpers
        assert run["budget"].get("max_total_tokens") is None
        assert config["authoring_seconds"] == 900 and config["cpu_budget"] == 15
        assert [name for group in stage["case_tiers"] for name in group] == [
            "dense-speed",
            "int8-readout-speed",
        ]
        controls.append(
            (
                run["grader"],
                run["task"],
                stage["tiers"],
                stage["objective"],
                config["arms"],
            )
        )
    assert controls[0] == controls[1] == controls[2]


def test_fresh_el3_controls_share_the_qualified_block_roster_and_budget():
    from pathlib import Path

    from merlin.agent.config import read_settings

    directory = Path(__file__).resolve().parents[3] / "examples/experiments"
    panels = []
    controls = [read_settings(directory / f"full/el3-{mode}.yaml")
                for mode in ("no-cca", "team-no-cca", "fixed-allocation", "adaptive-allocation")]
    teams = [next(s for s in c["run"]["stages"] if s.get("team")) for c in controls[1:]]
    assert [s.get("max_concurrent_authors") for s in teams] == [None, 3, 3]
    assert [s["specialists"] for s in teams] == ["auto", "auto-fixed", "auto"]
    for study in controls:
        assert (study["cpu_budget"], study["authoring_seconds"]) == (15, 14400)
        run = study["run"]
        assert run["grader"] == controls[0]["run"]["grader"]
        tiers = {tier["name"]: tier for tier in run["grader"]["tiers"]}
        panels.append(tiers["model-development"]["argv"])
        assert all("layer-forms" in stage["tiers"] for stage in run["stages"])
        assert "cycle-approx" in tiers["layer-forms"]["argv"]
    assert all(panel == panels[0] for panel in panels)
    assert panels[0][panels[0].index("--sites") + 1] == "4"


def test_interrupted_turn_recovery_uses_each_counter_once(tmp_path):
    root = tmp_path / "run"
    worker = root / "stages/tune/gen-0/arm-0"
    worker.mkdir(parents=True)
    (root / "stages.json").write_text(json.dumps({"status": "done", "stages": []}))
    home = tmp_path / "home"
    log = home / "sessions/2026/12/27/rollout-test-lead.jsonl"
    log.parent.mkdir(parents=True)
    total = {"input_tokens": 20, "cached_input_tokens": 5, "output_tokens": 4}
    count = {"type": "token_count", "info": {"total_token_usage": total}}
    events = [
        {"type": "task_started", "turn_id": "a"},
        count, count,
        {"type": "turn_aborted", "turn_id": "a"},
        {"type": "task_started", "turn_id": "b"},
        {"type": "token_count", "info": {"total_token_usage": dict(total, input_tokens=30)}},
        {"type": "task_complete", "turn_id": "b"},
    ]
    meta = {"type": "session_meta", "payload": {"id": "lead"}}
    with log.open("w") as f:
        print(json.dumps(meta), file=f)
        for i, event in enumerate(events):
            print(json.dumps({"timestamp": f"2026-12-27T20:00:0{i}Z", "type": "event_msg", "payload": event}), file=f)
    rows = [{"index": i, "thread_id": "lead", "turn_status": status, "usage_complete": False}
            for i, status in enumerate(("timed_out", "completed"))]
    (worker / "checkpoint").mkdir()
    state = worker / "checkpoint/state.json"
    state.write_text(json.dumps({"rounds": rows}))
    assert not telemetry.summarize(root)["usage"]
    recovered = telemetry.summarize(root, session_home=home)
    assert not recovered["usage_complete"]
    assert recovered["usage"]["input_tokens"] == 30 and recovered["usage"]["output_tokens"] == 4
    assert [r["usage"]["input_tokens"] for r in recovered["attempts"]] == [20, 10]
    # Existing totals are authoritative. Inconsistent history must never be grafted onto a run.
    rows[0]["usage"] = total
    state.write_text(json.dumps({"rounds": rows, "usage": total}))
    assert telemetry.summarize(root, session_home=home)["usage"] == recovered["usage"]
    rows[0]["usage"] = {"input_tokens": 99}
    state.write_text(json.dumps({"rounds": rows, "usage": rows[0]["usage"]}))
    assert telemetry.summarize(root, session_home=home)["usage"] == {"input_tokens": 99}


def test_response_meter_reconciles_abort_and_zero_delta_without_double_counting(tmp_path):
    from merlin.agent.codex.accounting import metered_turns
    from merlin.agent.codex.events import Usage

    log = tmp_path / "sessions/2026/12/27/rollout-test-lead.jsonl"
    log.parent.mkdir(parents=True)
    usage = Usage(24, 5, 9, 4)
    counts = dict(usage.to_dict(), total_tokens=usage.total_tokens)
    event = {"type": "token_count", "info": {"total_token_usage": counts, "last_token_usage": counts}}
    events = [
        {"type": "task_started", "turn_id": "a"}, event, event,
        {"type": "turn_aborted", "turn_id": "a"},
        {"type": "task_started", "turn_id": "b"}, event,
        {"type": "turn_aborted", "turn_id": "b"},
        {"type": "task_started", "turn_id": "c"},
        {"type": "turn_aborted", "turn_id": "c"},
    ]
    with log.open("w") as stream:
        print(json.dumps({"type": "session_meta", "payload": {"id": "lead"}}), file=stream)
        for i, payload in enumerate(events):
            record = {"timestamp": f"2026-12-27T20:00:0{i}Z", "type": "event_msg", "payload": payload}
            print(json.dumps(record), file=stream)
    first, second, missing = metered_turns(tmp_path, "lead")
    assert first.reconciled and not first.completed and first.usage == usage and len(first.responses) == 1
    assert second.reconciled and second.usage == Usage() and not second.responses
    assert not missing.reconciled and missing.usage is None


def test_milestones_use_gate_and_grade_clocks_and_complete_objective(tmp_path):
    stage = dict(name="train", status="running", started_at=10, gates=["correct"],
                 plan={"objective": dict(tier="a", also=["b"])})
    (tmp_path / "stages.json").write_text(json.dumps(dict(status="running", stages=[stage])))
    worker = tmp_path / "stages/train/gen-0/arm-0/checkpoint"
    worker.mkdir(parents=True)
    measures = {k: dict(passed=True, metrics=dict(speedup=value)) for k, value in [("a", 2), ("b", 8)]}
    rows = []
    for index in range(3):
        verdict = dict(passed=True, checks=[dict(name="correct/program", passed=True)],
                       measured=measures if index else {"a": measures["a"]}, gates_finished_at=11 + index)
        rows.append(dict(index=index, commit=str(index), audit=dict(clean=True), verdict=verdict,
                         grader_finished_at=20 + index, graded_at=24, pending=index == 1))
    (worker / "state.json").write_text(json.dumps(dict(rounds=rows)))
    result = telemetry.summarize(tmp_path)["stage_milestones"]["train"]
    assert result["first_gate_pass"]["round"] == 0
    assert result["first_gate_pass"]["elapsed_s"] == 1 and not result["first_gate_pass"]["upper_bound"]
    assert result["first_score"]["round"] == 2 and result["first_score"]["score"] == pytest.approx(4)
    assert result["first_score"]["elapsed_s"] == 12 and result["first_score"]["feedback_delay_s"] == 2
    assert result["promoted_s"] is None


def test_direct_measurements_in_a_multi_configuration_recipe(tmp_path):
    roots = [_continuation(tmp_path / name, 90) for name in ("one", "two")]
    for root in roots:
        prep = root.parents[1] / "prep.json"
        data = json.loads(prep.read_text())
        del data["prompt_sha256s"], data["run_config_sha256"]
        data["run_configs"] = {"test.yaml#variant": dict(sha256="config", prompts={"compiler": "same"})}
        prep.write_text(json.dumps(data))
        manifest = root / "stages.json"
        record = json.loads(manifest.read_text())
        record.update(config="test.yaml", config_variant="variant")
        del record["stages"][0]["plan"]["case_tiers"]
        manifest.write_text(json.dumps(record))
        for path in (root / "stages/tuning/grades").glob("*.json"):
            grade = json.loads(path.read_text())
            m = grade["measured"]["dense"]["metrics"]
            del m["baseline_cycles_by_program"], m["paired_timing_count"], m["qualified_baseline_sha256"]
            path.write_text(json.dumps(grade))
    result = telemetry.compare_continuations(roots)
    assert result["protocol"]["prompts"] == {"compiler": "same"}
    path = roots[0] / "stages/tuning/grades/result.json"
    grade = json.loads(path.read_text())
    m = grade["measured"]["dense"]["metrics"]
    for change in (dict(workload_sha256="f" * 64), dict(invocation_protocol=WARM_PROTOCOL)):
        grade["measured"]["dense"]["metrics"] = m | change
        path.write_text(json.dumps(grade))
        with pytest.raises(ValueError, match="changed the cases or measurement domain"):
            telemetry.compare_continuations(roots)
    with pytest.raises(ValueError, match="incomplete timing"):
        grade["measured"]["dense"]["metrics"] = m | dict(paired_timing_count=1)
        path.write_text(json.dumps(grade))
        telemetry.compare_continuations(roots)


def test_resumed_overruns_explain_token_spend_without_affecting_scores(tmp_path):
    root = _continuation(tmp_path / "a", 40)
    worker = root / "stages/tuning/gen-0/arm-0"
    path = worker / "checkpoint/state.json"
    state = json.loads(path.read_text())
    state["usage"] = {"output_tokens": 30}
    state["overrun"] = []
    for suffix, count in ((".overrun", 10), (".overrun-2", 20)):
        directory = worker / "rounds" / ("000" + suffix) / "author/attempt-0"
        directory.mkdir(parents=True)
        usage = dict(output_tokens=count, input_tokens=0, cached_input_tokens=0, reasoning_output_tokens=0)
        state["overrun"].append(dict(index=0, thread_id="lead", usage=usage, usage_complete=True))
        (directory / "meter.json").write_text(json.dumps(dict(
            thread="lead", reconciled=True, usage=usage, started_at=0, ended_at=2, completed=True,
            responses=[dict(timestamp=1, **usage)])))
    path.write_text(json.dumps(state))
    result = telemetry.summarize(root)
    assert len(result["attempts"]) == 1
    assert [r["responses"][0]["output_tokens"] for r in result["overruns"]] == [10, 20]
    assert result["usage"]["output_tokens"] == 30
