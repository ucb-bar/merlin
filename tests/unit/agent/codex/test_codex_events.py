from pathlib import Path

from merlin.agent.codex.events import AgentEvent, EventKind, ItemKind, Usage, from_exec_json, normalize_item
from merlin.agent.codex.overrides import toml_value
from merlin.agent.codex.sandbox import permission_profile
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.turn import TurnStatus, classify


def test_usage_keeps_codex_subsets():
    u = Usage.from_mapping(
        {"input_tokens": 1000, "cached_input_tokens": 600, "output_tokens": 200, "reasoning_output_tokens": 50}
    )
    assert u.fresh_input_tokens == 400
    assert u.total_tokens == 1200  # reasoning is already inside output
    assert Usage.from_mapping({"inputTokens": 5, "cachedInputTokens": 2}) == Usage(5, 2, 0, 0)
    assert Usage.from_mapping({}) is None
    assert Usage.from_mapping({"input_tokens": True}) is None
    assert (Usage(10, 4, 3, 1) - Usage(4, 1, 1, 0)) == Usage(6, 3, 2, 1)


def test_exec_and_sdk_items_normalize_alike():
    cli = normalize_item(
        {"id": "a", "type": "command_execution", "command": "ls", "aggregated_output": "x", "exit_code": 0}
    )
    sdk = normalize_item(
        {"id": "a", "type": "commandExecution", "command": "ls", "aggregated_output": "x", "exit_code": 0}
    )
    assert cli.kind is sdk.kind is ItemKind.COMMAND
    assert (cli.command, cli.output, cli.exit_code) == (sdk.command, sdk.output, sdk.exit_code)
    change = normalize_item(
        {"id": "b", "type": "fileChange", "changes": [{"path": "k.py", "kind": "update", "diff": ""}]}
    )
    assert change.kind is ItemKind.FILE_CHANGE and change.paths == ("k.py",)
    reasoning = normalize_item({"id": "c", "type": "reasoning", "summary": ["one", "two"]})
    assert reasoning.text == "one\ntwo"


def test_exec_events():
    assert from_exec_json({"type": "thread.started", "thread_id": "t"}).thread_id == "t"
    done = from_exec_json({"type": "turn.completed", "usage": {"input_tokens": 3}})
    assert done.kind is EventKind.TURN_COMPLETED and done.usage == Usage(3)
    failed = from_exec_json({"type": "turn.failed", "error": {"message": "boom"}})
    assert failed.kind is EventKind.TURN_FAILED and failed.error == "boom"
    assert from_exec_json({"type": "something.new"}) is None
    warning = from_exec_json({"type": "item.completed", "item": {"type": "error", "severity": "warning", "message": "warn"}})
    assert warning.kind is EventKind.WARNING and warning.error == "warn"
    child = from_exec_json({"type": "item.completed", "item": {"type": "sub_agent_activity", "kind": "completed"}})
    assert child.item.kind is ItemKind.SUBAGENT_ACTIVITY and child.item.text == "completed"


def _work():
    return [
        AgentEvent(EventKind.ITEM_COMPLETED, item=normalize_item({"id": "1", "type": "file_change", "changes": []}))
    ]


def test_classify_order():
    assert classify([], completed=True, timed_out=False, error=None)[0] is TurnStatus.COMPLETED
    assert classify(_work(), completed=False, timed_out=True, error="rate limit")[0] is TurnStatus.TIMED_OUT
    assert classify([], completed=False, timed_out=False, error="429 Too Many Requests")[0] is TurnStatus.RATE_LIMITED
    # Work already happened: the error does not make the round retryable.
    assert classify(_work(), completed=False, timed_out=False, error="429")[0] is TurnStatus.FAILED
    assert (
        classify(_work(), completed=False, timed_out=False, error="x", error_code="usageLimitExceeded")[0]
        is TurnStatus.QUOTA_EXHAUSTED
    )
    assert classify([], completed=False, timed_out=False, error="not logged in")[0] is TurnStatus.DID_NOT_RUN
    assert classify(_work(), completed=False, timed_out=False, error="x", error_code="contextWindowExceeded") == (
        TurnStatus.FAILED,
        True,
    )


def test_nested_run_does_not_grant_launcher_or_grader_directories(tmp_path, monkeypatch):
    checkout = tmp_path / "launcher"
    root = checkout / "out" / "snapshot"
    design = root / "examples" / "design"
    toolchain = tmp_path / "tools"
    for directory in (design, toolchain, root / "src"):
        directory.mkdir(parents=True)
    monkeypatch.chdir(checkout)
    monkeypatch.syspath_prepend(str(checkout))
    monkeypatch.setenv("PYTHONPATH", str(root.parent))
    monkeypatch.setenv("MERLIN_REPO_ROOT", str(root))
    monkeypatch.setenv("MERLIN_BASELINE", str(root / "examples"))
    monkeypatch.setenv("MERLIN_MLIR_INSTALL", str(toolchain))
    files = permission_profile(CodexSettings(read=(design,)))["filesystem"]
    assert files[str(design)] == files[str(toolchain)] == "read"
    assert all(str(parent) not in files for parent in design.parents)


def test_permission_profile_reads_only_what_it_is_given(tmp_path, monkeypatch):
    home, run, grader = tmp_path / "home", tmp_path / "run", tmp_path / "grader"
    for folder in (home / "tmp", home / "sessions", run / "scratch", grader / "inputs"):
        folder.mkdir(parents=True)
    (home / "auth.json").write_text("{}")
    (home / "auth.json.bak-1").write_text("{}")
    (tmp_path / "link").symlink_to(grader)
    monkeypatch.setenv("CODEX_HOME", str(home))
    settings = CodexSettings(deny_read=(grader,), read=(run, grader / "inputs", tmp_path / "link"), temp=run / "scratch")
    profile = permission_profile(settings)
    files = profile["filesystem"]
    # No built-in profile is extended: a path that the table does not name does not exist for the command.
    assert "extends" not in profile and files[":minimal"] == "read" and files[":project_roots"] == "write"
    assert not any(Path(path) in (Path.home(), *Path.home().parents) for path in files)
    # Credentials and old transcripts are hidden; CODEX_HOME/tmp (the sandbox helper) is not.
    assert {path for path, access in files.items() if access == "deny"} == {
        str(p) for p in (grader, home / "auth.json", home / "auth.json.bak-1", home / "sessions")}  # fmt: skip
    assert files[str(home / "tmp")] == files[str(run)] == "read" and files[str(run / "scratch")] == "write"
    # Neither a grant inside a hidden folder nor a link to it reopens it.
    assert str(grader / "inputs") not in files and str(tmp_path / "link") not in files
    assert profile["network"] == {"enabled": False}
    assert permission_profile(CodexSettings(sandbox="read-only"))["filesystem"][":project_roots"] == "read"
    assert toml_value({"a": [1, True], "b/c": 'x"y'}) == '{"a"=[1, true], "b/c"="x\\"y"}'
