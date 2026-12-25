import json
import sys
from pathlib import Path

from merlin.agent.codex.events import EventKind, ItemKind, Usage, completed_items
from merlin.agent.codex.runners import claude as claude_runner
from merlin.agent.codex.runners.claude import ClaudeRunner, error_code, settings_document
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.tools import McpServer, Toolset
from merlin.agent.codex.turn import TurnRequest, TurnStatus

FAKE = str(Path(__file__).with_name("fake_claude.py"))
SCHEMA = {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}


def _runner(tmp_path, monkeypatch, scenario="ok", **overrides):
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", scenario)
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "calls.jsonl"))
    # The runner passes only a minimal environment; the fake reads its scenario from it, so pass those too.
    monkeypatch.setattr(claude_runner, "PASSED_ENV", (*claude_runner.PASSED_ENV, "FAKE_CLAUDE_SCENARIO", "FAKE_CLAUDE_LOG"))
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    settings = CodexSettings(runner="claude", command=(sys.executable, FAKE), model="claude-sonnet-5-5",
                             effort="high", deny_read=(tmp_path / "grader",), **overrides)  # fmt: skip
    return ClaudeRunner(settings, ws, "be careful"), ws


def _calls(tmp_path):
    return [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]


def test_completed_turn_maps_stream_usage_and_tools(tmp_path, monkeypatch):
    runner, ws = _runner(tmp_path, monkeypatch)
    out = runner.run_turn(TurnRequest("do it", None, tmp_path / "turn", 30, output_schema=SCHEMA))
    assert out.status is TurnStatus.COMPLETED
    assert out.thread_id == "sess-1"
    assert json.loads(out.final_message) == {"status": "continue"}
    # Cache reads and writes are input; reads are the cached part.
    assert out.usage == Usage(input_tokens=1000, cached_input_tokens=900, output_tokens=50, reasoning_output_tokens=20)
    assert out.tool_calls == {"shell": 2, "apply_patch": 1, "merlin.oot_run": 1, "spawn_agent": 1}
    assert out.helper_threads == 1
    items = completed_items(out.events)
    command = next(i for i in items if i.kind is ItemKind.COMMAND and i.command == "pytest -q")
    assert command.output == "1 passed" and command.exit_code == 0
    mcp = next(i for i in items if i.kind is ItemKind.TOOL_CALL)
    assert mcp.text == "merlin.oot_run" and mcp.exit_code == 1 and '"count": 2' in mcp.command
    assert next(i for i in items if i.kind is ItemKind.FILE_CHANGE).paths == ("kernel.py",)
    started = next(e for e in out.events if e.kind is EventKind.THREAD_STARTED)
    assert started.extra["tools"] == ["Bash", "Read", "mcp__merlin__oot_run"]
    call = _calls(tmp_path)[0]
    assert call["stdin"] == "do it" and "--json-schema" in call["argv"] and "--resume" not in call["argv"]
    # The sandbox's zero-byte mount points are removed; the agent's own file stays.
    assert sorted(p.name for p in ws.iterdir()) == ["kernel.py"]
    removed = json.loads((tmp_path / "turn" / "sandbox-stubs-removed.json").read_text())
    assert set(removed) == {".env", ".gitmodules", "package.json", "node_modules/"}


def test_resumed_turn_reports_its_own_usage(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch)
    first = runner.run_turn(TurnRequest("a", None, tmp_path / "t1", 30))
    second = runner.run_turn(TurnRequest("b", first.thread_id, tmp_path / "t2", 30, first.thread_usage))
    assert second.thread_id == first.thread_id
    assert second.thread_usage.input_tokens == 2 * first.thread_usage.input_tokens
    assert second.usage == first.thread_usage
    argv = _calls(tmp_path)[1]["argv"]
    assert argv[argv.index("--resume") + 1] == "sess-1"


def test_session_limit_is_quota_and_429_is_rate_limit(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch, scenario="quota")
    out = runner.run_turn(TurnRequest("a", None, tmp_path / "t1", 30))
    assert out.status is TurnStatus.QUOTA_EXHAUSTED
    runner, _ = _runner(tmp_path, monkeypatch, scenario="rate")
    assert runner.run_turn(TurnRequest("a", None, tmp_path / "t2", 30)).status is TurnStatus.RATE_LIMITED
    assert error_code("You've hit your weekly limit") == "usageLimitExceeded"
    assert error_code("API Error: 529 overloaded") == "rateLimitExceeded"
    assert error_code("syntax error") is None


def test_settings_confine_bash_and_file_tools(tmp_path):
    server = McpServer("merlin", ("python", "-m", "broker"), tools=("oot_run",))
    settings = CodexSettings(runner="claude", deny_read=(tmp_path / "grader",), tools=Toolset(mcp=(server,)))
    doc = settings_document(settings, tmp_path / "ws", tmp_path / "home")
    sandbox, permissions = doc["sandbox"], doc["permissions"]
    assert sandbox["enabled"] and sandbox["failIfUnavailable"] and not sandbox["allowUnsandboxedCommands"]
    assert sandbox["network"] == {"allowedDomains": []}
    hidden = str((tmp_path / "grader").resolve())
    assert hidden in sandbox["filesystem"]["denyRead"]
    assert str(tmp_path / "home" / ".claude") in sandbox["filesystem"]["denyRead"]
    assert f"Read(/{hidden}/**)" in permissions["deny"] and f"Edit(/{hidden})" in permissions["deny"]
    assert permissions["blockWritesOutsideWorkingDirectories"] is True
    assert "mcp__merlin__oot_run" in permissions["allow"] and "Task" in permissions["allow"]
    no_helpers = settings_document(CodexSettings(runner="claude", helpers=0), tmp_path, tmp_path)
    assert "Task" not in no_helpers["permissions"]["allow"]


def test_argv_isolates_the_session(tmp_path):
    runner = ClaudeRunner(CodexSettings(runner="claude", command=("claude",), model="m", effort="high"), tmp_path, "")
    files = {"settings": tmp_path / "s.json", "instructions": tmp_path / "i.md"}
    argv = runner.build_argv(TurnRequest("p", None, tmp_path, 1), files)
    assert argv[:2] == ["claude", "-p"] and argv[argv.index("--effort") + 1] == "high"
    assert argv[argv.index("--setting-sources") + 1] == "" and "--strict-mcp-config" in argv
    assert "--mcp-config" not in argv and "WebFetch" in argv and "--append-system-prompt-file" in argv
    env = runner.environment()
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert not {k for k in env if "KEY" in k or "TOKEN" in k}


def test_claude_temp_root_is_never_masked(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_TMPDIR", str(tmp_path / "t"))
    root = claude_runner.claude_tmp_root()
    kept, dropped = claude_runner.hideable([tmp_path / "t", root, root / "s", tmp_path / "grader"])
    assert dropped == [(tmp_path / "t").resolve(), root.resolve()]
    assert kept == [(root / "s").resolve(), (tmp_path / "grader").resolve()]
    runner = ClaudeRunner(CodexSettings(runner="claude"), tmp_path / "ws", "")
    assert runner.environment()["GIT_CEILING_DIRECTORIES"] == str(tmp_path.resolve())


def test_cut_off_turn_counts_streamed_requests_as_a_lower_bound():
    stream = claude_runner.ClaudeStream()
    stream.feed({"type": "system", "subtype": "init", "session_id": "s"})
    message = {"id": "m1", "content": [{"type": "text", "text": "a"}],
               "usage": {"input_tokens": 5, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 10,
                         "output_tokens": 7}}
    stream.feed({"type": "assistant", "parent_tool_use_id": None, "message": message})
    stream.feed({"type": "assistant", "parent_tool_use_id": None, "message": {**message, "content": []}})
    assert stream.thread_usage() is None
    assert stream.streamed_usage() == Usage(input_tokens=115, cached_input_tokens=100, output_tokens=7)


def test_only_the_author_s_own_session_folder_of_claude_is_readable(tmp_path):
    home, workspace = tmp_path / "home", tmp_path / "work"
    own = claude_runner.own_session_files(workspace, home)
    for path in (own, own.parent / "other", home / ".claude/memory"):
        path.mkdir(parents=True)
    document = settings_document(CodexSettings(runner="claude"), workspace, home)
    denied = {rule for rule in document["permissions"]["deny"] if rule.startswith("Read(")}
    assert {f"Read(/{own.parent / 'other'})", f"Read(/{home / '.claude/memory'})"} <= denied
    assert not any(f"Read(/{path})" in denied for path in (own, *own.parents))
    assert document["sandbox"]["filesystem"]["allowRead"] == [str(own)]
    assert str(home / ".claude") in document["sandbox"]["filesystem"]["denyRead"]
