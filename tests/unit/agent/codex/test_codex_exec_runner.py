import json
import sys
from dataclasses import replace
from pathlib import Path

from merlin.agent.codex.events import Usage
from merlin.agent.codex.runners.exec import CodexExecRunner
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.turn import TurnRequest, TurnStatus

SCHEMA = {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}

FAKE = str(Path(__file__).with_name("fake_codex.py"))


def _runner(tmp_path, monkeypatch, scenario="ok"):
    monkeypatch.setenv("FAKE_CODEX_SCENARIO", scenario)
    monkeypatch.setenv("FAKE_CODEX_LOG", str(tmp_path / "calls.jsonl"))
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = CodexSettings(command=(sys.executable, FAKE), effort="low", deny_read=(tmp_path / "grader",))
    return CodexExecRunner(settings, ws, "be careful"), ws


def _calls(tmp_path):
    return [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]


def test_argv_for_new_and_resumed_threads(tmp_path):
    r = CodexExecRunner(CodexSettings(model="m", effort="high"), tmp_path, "")
    new = r.build_argv(TurnRequest("p", None, tmp_path, 1), tmp_path / "f", tmp_path / "s")
    assert new[:2] == ["codex", "exec"] and new[-1] == "-"
    assert "-C" in new and "--color" in new and "--sandbox" not in new
    assert 'default_permissions="merlin-loop"' in new
    assert 'model_reasoning_effort="high"' in new
    resumed = r.build_argv(TurnRequest("p", "T1", tmp_path, 1), tmp_path / "f", tmp_path / "s")
    assert resumed[:3] == ["codex", "exec", "resume"] and resumed[-2:] == ["T1", "-"]
    # `codex exec resume` rejects these options.
    assert not {"-C", "--color", "--sandbox"} & set(resumed)


def test_completed_turn_records_everything(tmp_path, monkeypatch):
    runner, ws = _runner(tmp_path, monkeypatch)
    out = runner.run_turn(TurnRequest("do it", None, tmp_path / "turn", 30, output_schema=SCHEMA))
    assert out.status is TurnStatus.COMPLETED
    assert out.thread_id == "thread-1"
    assert json.loads(out.final_message) == {"status": "continue", "summary": "edited kernel", "next_steps": []}
    assert out.usage.total_tokens == 1200
    assert (ws / "kernel.py").read_text() == "# edited\n"
    assert _calls(tmp_path)[0]["stdin"] == "do it"
    turn = tmp_path / "turn"
    assert len((turn / "events.raw.jsonl").read_text().splitlines()) == 6
    assert (turn / "prompt.md").read_text() == "do it"
    assert json.loads((turn / "output.schema.json").read_text()) == SCHEMA
    assert "--output-schema" in json.loads((turn / "argv.json").read_text())


def test_free_text_turn_has_no_output_schema(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch)
    runner.run_turn(TurnRequest("do it", None, tmp_path / "turn", 30))
    assert "--output-schema" not in json.loads((tmp_path / "turn" / "argv.json").read_text())


def test_resume_passes_thread_id_and_subtracts_earlier_turns(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch)
    before = Usage(1000, 600, 200, 50)
    out = runner.run_turn(TurnRequest("again", "thread-9", tmp_path / "turn", 30, thread_usage=before))
    assert out.thread_id == "thread-9"
    assert _calls(tmp_path)[0]["argv"][-2:] == ["thread-9", "-"]
    assert out.thread_usage == Usage(2000, 1200, 400, 100)
    assert out.usage == Usage(1000, 600, 200, 50)
    # Without a baseline the turn's own spend is unknown, not the whole thread.
    assert runner.run_turn(TurnRequest("again", "thread-9", tmp_path / "turn2", 30)).usage is None


def test_rate_limited_before_work(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch, "rate")
    out = runner.run_turn(TurnRequest("x", None, tmp_path / "turn", 30))
    assert out.status is TurnStatus.RATE_LIMITED
    assert out.usage is None  # unknown, not zero


def test_crash_is_did_not_run_with_stderr(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch, "crash")
    out = runner.run_turn(TurnRequest("x", None, tmp_path / "turn", 30))
    assert out.status is TurnStatus.DID_NOT_RUN
    assert "not logged in" in out.error


def test_timeout_kills_the_turn(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch, "hang")
    out = runner.run_turn(TurnRequest("x", None, tmp_path / "turn", 1.5))
    assert out.status is TurnStatus.TIMED_OUT
    assert out.duration_s < 20


def test_cli_missing_resume_baseline_uses_only_current_metered_turn(tmp_path, monkeypatch):
    from merlin.agent.codex.accounting import MeteredTurn
    from merlin.agent.codex.runners import exec as cli

    runner, _ = _runner(tmp_path, monkeypatch)
    runner.settings = replace(runner.settings, helpers=0)
    total = Usage(2000, 1200, 400, 100)
    delta = Usage(800, 600, 100, 10)
    old = MeteredTurn(10, 20, total - delta, total - delta, False)
    current = MeteredTurn(1e10, 1e10 + 1, delta, total, True)
    monkeypatch.setattr(cli, "metered_turns", lambda *_: [old, current])
    out = runner.run_turn(TurnRequest("again", "thread-9", tmp_path / "turn", 30))
    assert out.usage == delta and out.thread_usage == total and out.usage_complete


def test_cli_timeout_preserves_metered_baseline_as_lower_bound(tmp_path, monkeypatch):
    from merlin.agent.codex.accounting import MeteredTurn
    from merlin.agent.codex.runners import exec as cli

    runner, _ = _runner(tmp_path, monkeypatch, "hang")
    runner.settings = replace(runner.settings, helpers=0)
    total = Usage(100, 40, 50, 20)
    aborted = MeteredTurn(1e10, 1e10 + 1, total, total, False)
    monkeypatch.setattr(cli, "metered_turns", lambda *_: [aborted])
    outcome = runner.run_turn(TurnRequest("start", None, tmp_path / "turn", 1.5))
    assert outcome.status is TurnStatus.TIMED_OUT
    assert outcome.thread_usage == outcome.usage == total
    assert not outcome.usage_complete


def test_completed_response_receipt_survives_session_removal(tmp_path, monkeypatch):
    from merlin.agent.codex.accounting import MeteredTurn, saved_reading
    from merlin.agent.codex.runners import exec as cli

    runner, _ = _runner(tmp_path, monkeypatch)
    runner.settings = replace(runner.settings, helpers=0)
    total = Usage(1000, 600, 200, 50)
    reading = MeteredTurn(1e10, 1e10 + 1, total, total, True, ((1e10, total),), True)
    monkeypatch.setattr(cli, "metered_turns", lambda *_: [reading])
    turn = tmp_path / "rounds/000/author/attempt-0"
    turn.parent.mkdir(parents=True)
    outcome = runner.run_turn(TurnRequest("start", None, turn, 30))
    row = {"index": 0, "thread_id": outcome.thread_id, "usage": outcome.usage.to_dict()}
    assert saved_reading(tmp_path, row).responses == reading.responses
    assert saved_reading(tmp_path, dict(row, thread_id="wrong")) is None
