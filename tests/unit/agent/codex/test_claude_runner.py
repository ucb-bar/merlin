import json
import subprocess
import sys
from pathlib import Path

from merlin.agent.codex import CodexSettings, McpServer, Toolset
from merlin.agent.codex.events import Usage
from merlin.agent.codex.runners.claude import ClaudeRunner
from merlin.agent.codex.turn import TurnRequest, TurnStatus

FAKE = str(Path(__file__).with_name("fake_claude.py"))


def _run(tmp_path, scenario, timeout=30, **request):
    workspace = tmp_path / scenario
    workspace.mkdir()
    runner = ClaudeRunner(CodexSettings(runner="claude", command=(sys.executable, FAKE)), workspace, "be careful")
    return runner.run_turn(TurnRequest("do it", None, tmp_path / "turn", timeout, **request))


def test_a_completed_turn_reports_tools_usage_and_the_structured_reply(tmp_path):
    out = _run(tmp_path, "ok", thread_usage=Usage(5, 1, 1, 0))
    assert (out.status, out.thread_id) == (TurnStatus.COMPLETED, "session-1")
    assert out.usage == Usage(1000, 900, 200, 0) and out.thread_usage == Usage(1005, 901, 201, 0)
    assert out.tool_calls == {"shell": 1, "apply_patch": 1, "merlin.oot_run": 1}
    assert json.loads(out.final_message) == {"status": "done"}
    items = {e.item.id: e.item for e in out.events if e.kind == "item_completed"}
    assert (items["t1"].command, items["t1"].output) == ("ls", "a.py")
    assert items["t2"].paths == ("a.py",)
    assert items["t3"].command == 'merlin.oot_run {"count": 2}' and items["t3"].output == "passed"


def test_a_spent_quota_a_crash_and_a_timeout_are_told_apart(tmp_path):
    assert _run(tmp_path, "quota").status is TurnStatus.QUOTA_EXHAUSTED
    crashed = _run(tmp_path, "crash")
    assert crashed.status is TurnStatus.DID_NOT_RUN and "not logged in" in crashed.error
    hung = _run(tmp_path, "hang", timeout=1)
    assert hung.status is TurnStatus.TIMED_OUT and hung.thread_id == "session-1" and not hung.usage_complete


def test_hidden_paths_network_and_tools_follow_the_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    broker = McpServer("merlin", ("python", "-m", "broker"), {"A": "1"}, tools=("oot_run",))
    settings = CodexSettings(runner="claude", deny_read=(tmp_path / "grader",), tools=Toolset(mcp=(broker,)), helpers=0)
    runner = ClaudeRunner(settings, tmp_path, "")
    box = runner.sandbox()["sandbox"]
    assert {str(tmp_path / "grader"), str(tmp_path / "claude-home")} <= set(box["filesystem"]["denyRead"])
    assert box["enabled"] and box["failIfUnavailable"] and not box["allowUnsandboxedCommands"]
    assert box["network"] == {"allowedDomains": []} and box["filesystem"]["denyWrite"] == []
    argv = runner.build_argv(TurnRequest("p", "session-1", tmp_path, 1), tmp_path / "s", tmp_path / "m")
    assert argv[0] == "claude" and argv[-2:] == ["--resume", "session-1"]
    assert argv[argv.index("--tools") + 1] == "Bash,Read,Edit,Write"
    assert argv[argv.index("--allowedTools") + 1] == "mcp__merlin__oot_run"


def test_the_task_inputs_can_be_read_and_not_changed(tmp_path):
    spec, workspace = tmp_path / "spec", tmp_path / "workspace"
    spec.mkdir()
    runner = ClaudeRunner(CodexSettings(runner="claude", read=(spec, tmp_path / "missing")), workspace, "be careful")
    argv = runner.build_argv(TurnRequest("p", None, tmp_path, 1), tmp_path / "s", tmp_path / "m")
    assert argv[-2:] == ["--add-dir", str(spec)]
    config = runner.sandbox()
    assert config["sandbox"]["filesystem"]["denyWrite"] == [str(spec)]
    assert config["permissions"]["deny"] == ["Agent(model:*)", f"Edit(/{spec}/**)"]
    assert "in full" in argv[argv.index("--append-system-prompt") + 1]


def test_a_read_only_role_cannot_edit(tmp_path):
    runner = ClaudeRunner(CodexSettings(runner="claude", sandbox="read-only"), tmp_path, "")
    assert runner.sandbox()["sandbox"]["filesystem"]["denyWrite"] == [str(tmp_path)]
    argv = runner.build_argv(TurnRequest("p", None, tmp_path, 1), tmp_path / "s", tmp_path / "m")
    assert argv[argv.index("--tools") + 1] == "Bash,Read,Agent"


def test_a_turn_starts_no_more_helpers_than_its_limit(tmp_path):
    for limit in (0, 2):
        turn = tmp_path / f"it's turn {limit}"
        turn.mkdir()
        rule, = ClaudeRunner(CodexSettings(runner="claude", helpers=limit), tmp_path, "").helper_limit(turn)["hooks"]["PreToolUse"]
        calls = [subprocess.run(["sh", "-c", rule["hooks"][0]["command"]], capture_output=True, text=True) for _ in range(4)]
        assert rule["matcher"] == "Agent" and [call.returncode for call in calls] == [0] * limit + [2] * (4 - limit)
        assert str(limit) in calls[-1].stderr


def test_the_tools_know_when_each_turn_ends(tmp_path, monkeypatch):
    from merlin.agent.codex.runners import claude

    monkeypatch.setattr(claude.time, "time", lambda: 1000)
    server = McpServer("merlin", ("python", "-m", "broker"), {"A": "1"})
    runner = ClaudeRunner(CodexSettings(runner="claude", tools=Toolset(mcp=(server,))), tmp_path, "")
    assert runner.mcp_config(45)["mcpServers"]["merlin"]["env"] == {"A": "1", "MERLIN_TURN_DEADLINE": "1045"}
    assert server.env == {"A": "1"}
