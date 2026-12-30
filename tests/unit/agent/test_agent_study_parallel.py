"""Parallel studies: N runs at once in their own processes, with results and resumption independent of N.

The fake architects live at module level: runs go to spawned processes, which import them by name.
"""

import json
import logging
import time

import pytest

from tests.assertions import raises
from test_agent_study import _study

from merlin.agent import ConfigError
from merlin.agent.state import RoundRecord, RunState
from merlin.agent.study import CONSOLE, load_study, plan, run_study


class SlowArchitect:
    """Finishes like test_agent_study's fake, after a pause; records when it ran inside its own run directory."""

    pause = 1.0

    def __init__(self, config, extra_deny=()):
        self.config = config

    def run(self, resume=False):
        run_dir = self.config.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        print(f"agent turn for {run_dir.parent.name}/{run_dir.name}", flush=True)
        logging.getLogger("merlin.agent").info("logged by %s", run_dir.name)
        if self.config.experiment.feedback_level == "verdict" and not (run_dir / "retried").exists():
            (run_dir / "retried").touch()
            raise RuntimeError("the agent fell over")
        time.sleep(self.pause)
        usage = {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 10, "reasoning_output_tokens": 4}
        verdict = {"passed": True, "checks": [{"name": "a", "passed": True}], "tier": "public"}
        rounds = [RoundRecord(0, "completed", "T", verdict, {}, None, usage, 3.0, grade_s=1.5, tool_calls={"shell": 2})]
        final = {"passed": True, "fraction": 1.0, "seed": self.config.eval_seed}
        RunState("s", stop_reason="solved", rounds=rounds, usage=usage, final=final).save(run_dir)
        (run_dir / "ran.json").write_text(json.dumps({"start": start, "end": time.time(), "resume": resume}))


def _results(study):
    return {name: (study.out / name).read_text() for name in ("results.json", "results.md", "results.csv")}


def test_results_do_not_depend_on_how_many_run_at_once(tmp_path):
    arms = [{"level": 1}, {"level": 1, "without": ["public-check"]}]
    for name in ("serial", "wide"):
        (tmp_path / name).mkdir()
    serial = _study(tmp_path / "serial", arms, repeats=2)
    run_study(serial, architect=SlowArchitect)
    wide = _study(tmp_path / "wide", arms, repeats=2)
    rows = run_study(wide, architect=SlowArchitect, parallel=3)
    assert _results(serial) == _results(wide)
    assert [r["grant"] for r in rows] == ["EL1", "EL1-public-check"] and all(r["finished"] == 2 for r in rows)
    assert all(r.status == "done" for r in plan(wide)[0])


def test_at_most_n_runs_at_once_each_writing_only_its_own_run_directory(tmp_path):
    arms = [{"level": 1}, {"level": 1, "without": ["public-check"]}]
    study = _study(tmp_path, arms, repeats=2, parallel=2)
    assert study.parallel == 2
    run_study(study, architect=SlowArchitect)
    runs = plan(study)[0]
    spans = [json.loads((r.run_dir / "ran.json").read_text()) for r in runs]
    most = max(sum(s["start"] <= t["start"] < s["end"] for s in spans) for t in spans)
    assert most == 2  # two overlapped, never three
    for r in runs:
        console = (r.run_dir / CONSOLE).read_text()
        assert f"agent turn for {r.grant}/rep-{r.repeat}" in console and f"logged by rep-{r.repeat}" in console
        assert all(f"agent turn for {o.grant}/rep-{o.repeat}" not in console for o in runs if o != r)
    produced = {p.relative_to(study.out).parts[0] for p in study.out.iterdir()}
    assert produced == {"EL1", "EL1-public-check", "results.json", "results.md", "results.csv", "progress.svg"}


def test_a_failing_run_is_reported_and_the_others_finish(tmp_path, caplog):
    study = _study(tmp_path, [{"level": 1}, {"level": 1, "feedback_level": "verdict"}], repeats=2)
    plan_runs = plan(study)[0]
    with caplog.at_level(logging.INFO, logger="merlin.agent"):
        rows = run_study(study, architect=SlowArchitect, parallel=4)
    assert [r["finished"] for r in rows] == [2, 0]
    failures = [m for m in caplog.messages if "failed:" in m]
    assert len(failures) == 2 and all("RuntimeError: the agent fell over" in m for m in failures)
    assert "2 of 4 runs failed" in caplog.text
    assert [r.status for r in plan_runs] == ["done", "done", "new", "new"]
    run_study(study, architect=SlowArchitect, parallel=4)  # starting again runs what failed
    assert [r.status for r in plan(study)[0]] == ["done"] * 4


def test_a_failing_run_does_not_stop_a_serial_study_either(tmp_path, caplog):
    study = _study(tmp_path, [{"level": 1, "feedback_level": "verdict"}, {"level": 1}])
    with caplog.at_level(logging.ERROR, logger="merlin.agent"):
        rows = run_study(study, architect=SlowArchitect)
    assert [r["finished"] for r in rows] == [0, 1] and "the agent fell over" in caplog.text


def test_parallel_is_read_and_checked_from_the_study_file(tmp_path):
    study = _study(tmp_path, [{"level": 1}])
    assert study.parallel == 1
    raw = json.loads((tmp_path / "study.json").read_text())
    for bad in (0, -2, True, "3"):
        (tmp_path / "study.json").write_text(json.dumps({**raw, "parallel": bad}))
        with raises(ConfigError, contains="parallel"):
            load_study(tmp_path / "study.json")


def test_the_cli_takes_parallel_and_the_plan_shows_it(tmp_path, capsys):
    from merlin.agent.cli import main

    _study(tmp_path, [{"level": 1}], parallel=3)
    assert main(["study", str(tmp_path / "study.json"), "--out", str(tmp_path / "out"), "--plan"]) == 0
    assert "3 at once" in capsys.readouterr().out
    main(["study", str(tmp_path / "study.json"), "--out", str(tmp_path / "out"), "--plan", "--parallel", "5"])
    assert "5 at once" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["study", str(tmp_path / "study.json"), "--parallel", "0"])
