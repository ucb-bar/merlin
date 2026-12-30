"""Helper threads: the config that allows them, their usage and tool calls from session files, the CLI pin."""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tests.assertions import raises

from merlin.agent.codex import version
from merlin.agent.codex.events import Usage, completed_items, count_tool_calls, from_exec_json
from merlin.agent.codex.helpers import add_helpers, collect
from merlin.agent.codex.overrides import config_entries, sdk_config
from merlin.agent.codex.runners import create_runner
from merlin.agent.codex.runners.exec import CodexExecRunner
from merlin.agent.codex.settings import CodexSettings, ConfigError
from merlin.agent.codex.turn import TurnOutcome, TurnRequest, TurnStatus

FAKE = str(Path(__file__).with_name("fake_codex.py"))
T0 = time.time() - 3600  # the turn started an hour ago; the files are written now


def _stamp(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _session(home: Path, thread: str, records: list[tuple[float, str, dict]], meta: dict | None = None) -> Path:
    """A rollout file: session_meta, then (time, type, payload) records numbered by ordinal."""
    path = home / "sessions" / "2026" / "11" / "29" / f"rollout-2026-11-29T00-00-00-{thread}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        {"timestamp": _stamp(T0 - 100), "ordinal": 0, "type": "session_meta", "payload": {"id": thread, **(meta or {})}}
    ]
    for i, (t, kind, payload) in enumerate(records, start=1):
        lines.append({"timestamp": _stamp(t), "ordinal": i, "type": kind, "payload": payload})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def _child(parent: str, start: int) -> dict:
    return {"parent_thread_id": parent, "subagent_history_start_ordinal": start}


SPAWN = ("response_item", {"type": "function_call", "name": "spawn_agent", "namespace": "collaboration"})


def _tokens(inp: int, cached: int, out: int) -> tuple[str, dict]:
    total = {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out, "reasoning_output_tokens": 0}
    return "event_msg", {"type": "token_count", "info": {"total_token_usage": total}}


def _item(item: dict) -> tuple[str, dict]:
    return "event_msg", {"type": "item_completed", "item": item}


# ---- config -----------------------------------------------------------------------------------


def test_helpers_are_on_by_default_bounded_and_can_be_turned_off():
    default = dict(config_entries(CodexSettings()))
    assert default["agents.enabled"] is True and default["agents.max_concurrent_threads_per_session"] == 3
    off = dict(config_entries(CodexSettings(helpers=0)))
    assert off["agents.enabled"] is False and off["features.multi_agent"] is False
    assert "agents.max_concurrent_threads_per_session" not in off
    on = dict(config_entries(CodexSettings(helpers=2)))
    assert on["agents.enabled"] is True and on["agents.max_concurrent_threads_per_session"] == 2
    assert sdk_config(CodexSettings(helpers=2))["agents"] == {"enabled": True, "max_concurrent_threads_per_session": 2}


def test_helpers_and_cli_pin_are_read_validated_and_fingerprinted():
    s = CodexSettings.from_dict({"helpers": 3, "cli_version": "0.167.1"}, {}, Path)
    assert (s.helpers, s.cli_version) == (3, "0.167.1")
    assert CodexSettings.from_dict({}, {}, Path).helpers == 3
    assert CodexSettings.from_dict({"helpers": 0}, {}, Path).helpers == 0  # an explicit 0 still turns them off
    # A continued thread is dropped when the helper setting changes.
    assert CodexSettings(helpers=1).fingerprint() != CodexSettings().fingerprint()
    for bad in (-1, True, "2"):
        with raises(ConfigError, contains="codex.helpers"):
            CodexSettings(helpers=bad).validate()


# ---- tool calls -------------------------------------------------------------------------------


def test_tool_calls_are_counted_by_name_from_events():
    lines = [
        {"type": "command_execution", "command": "ls"},
        {"type": "command_execution", "command": "cat a"},
        {"type": "file_change", "changes": [{"path": "a.py"}]},
        {"type": "mcp_tool_call", "server": "merlin", "tool": "design_inspect", "arguments": {}},
        {"type": "web_search", "query": "x"},
        {"type": "collab_tool_call", "tool": "spawn_agent"},
        {"type": "collab_tool_call", "tool": "wait"},  # coordination, not counted
        {"type": "agent_message", "text": "done"},
    ]
    events = [from_exec_json({"type": "item.completed", "item": {"id": str(i), **x}}) for i, x in enumerate(lines)]
    events.append(from_exec_json({"type": "item.started", "item": {"id": "9", "type": "command_execution"}}))
    assert count_tool_calls(completed_items(events)) == {
        "shell": 2,
        "apply_patch": 1,
        "merlin.design_inspect": 1,
        "web_search": 1,
        "spawn_agent": 1,
    }


# ---- helper usage from session files ----------------------------------------------------------


def _family(home: Path) -> None:
    """A lead that spawned helper A in this turn; A spawned A2. A also worked in an earlier turn."""
    _session(home, "lead", [(T0 - 50, *SPAWN), (T0 + 1, *SPAWN), (T0 + 9, *_tokens(5000, 4000, 50))])
    _session(
        home,
        "A",
        [
            (T0 - 50, *SPAWN),  # copied from the lead's history: not A's
            (T0 - 50, *_tokens(9999, 0, 9)),  # copied too
            (T0 - 40, *_tokens(100, 50, 10)),  # A's earlier turn: the baseline
            (T0 + 2, *SPAWN),
            (T0 + 3, *_item({"type": "CommandExecution", "command": ["bash", "-lc", "ls"]})),
            (T0 + 4, *_item({"type": "McpToolCall", "server": "merlin", "tool": "cca_lift"})),
            (T0 + 4, *_item({"type": "CollabAgentToolCall", "tool": "wait"})),
            (T0 + 5, *_tokens(400, 250, 40)),
        ],
        _child("lead", 3),
    )
    _session(
        home,
        "A2",
        [(T0 + 6, *_item({"type": "FileChange", "changes": [{"path": "x"}]})), (T0 + 7, *_tokens(70, 20, 7))],
        _child("A", 1),
    )


def test_collect_sums_helpers_and_their_helpers_within_the_turn(tmp_path):
    _family(tmp_path)
    found = collect(tmp_path, "lead", T0)
    assert sorted(found.threads) == ["A", "A2"]
    # A: 400-100 in, 250-50 cached, 40-10 out; A2: all of it.
    assert found.usage == Usage(300 + 70, 200 + 20, 30 + 7, 0)
    assert found.tool_calls == {"spawn_agent": 2, "shell": 1, "merlin.cca_lift": 1, "apply_patch": 1}
    assert found.complete


def test_add_helpers_folds_into_the_outcome(tmp_path):
    _family(tmp_path)
    outcome = TurnOutcome(TurnStatus.COMPLETED, "lead", usage=Usage(5000, 4000, 50, 0), tool_calls={"shell": 3})
    add_helpers(outcome, tmp_path, T0)
    assert outcome.usage == Usage(5370, 4220, 87, 0)
    assert outcome.tool_calls == {"shell": 4, "spawn_agent": 2, "merlin.cca_lift": 1, "apply_patch": 1}
    assert (outcome.helper_threads, outcome.usage_complete) == (2, True)


def test_unreadable_helper_usage_makes_the_turn_a_lower_bound(tmp_path):
    # Two spawns, one helper file, and that helper never reported tokens.
    _session(tmp_path, "lead", [(T0 + 1, *SPAWN), (T0 + 2, *SPAWN)])
    _session(tmp_path, "A", [(T0 + 3, *_item({"type": "CommandExecution"}))], _child("lead", 1))
    outcome = TurnOutcome(TurnStatus.COMPLETED, "lead", usage=Usage(10, 0, 1, 0))
    add_helpers(outcome, tmp_path, T0)
    assert outcome.usage == Usage(10, 0, 1, 0) and outcome.usage_complete is False
    # Without the lead's own session file nothing can be checked.
    missing = TurnOutcome(TurnStatus.COMPLETED, "gone", usage=Usage(10, 0, 1, 0))
    add_helpers(missing, tmp_path, T0)
    assert missing.usage_complete is False


def test_exec_runner_adds_helpers_only_when_allowed(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_SCENARIO", "helper")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    request = TurnRequest("do it", None, tmp_path / "t0", 30)
    off = CodexExecRunner(CodexSettings(command=(sys.executable, FAKE), helpers=0), ws, "").run_turn(request)
    assert off.usage.total_tokens == 1200 and off.helper_threads == 0
    assert off.tool_calls == {"shell": 1, "apply_patch": 1}
    settings = CodexSettings(command=(sys.executable, FAKE), helpers=1)
    on = CodexExecRunner(settings, ws, "").run_turn(TurnRequest("do it", None, tmp_path / "t1", 30))
    assert on.usage == Usage(1300, 700, 220, 55) and on.thread_usage.total_tokens == 1200  # lead only
    assert on.tool_calls == {"shell": 2, "apply_patch": 1, "spawn_agent": 1}
    assert (on.helper_threads, on.usage_complete) == (1, True)


# ---- CLI version ------------------------------------------------------------------------------


def _versioned(tmp_path: Path, text: str) -> tuple[str, ...]:
    script = tmp_path / "codex_version.py"
    script.write_text(f"import sys\nprint({text!r}) if sys.argv[1:] == ['--version'] else sys.exit(2)\n")
    return (sys.executable, str(script))


def test_cli_version_is_detected_and_a_pin_is_enforced(tmp_path):
    command = _versioned(tmp_path, "codex-cli 0.167.1")
    assert version.number("codex-cli 0.167.1") == "0.167.1"
    runner = create_runner(CodexSettings(command=command, cli_version="0.167.1"), tmp_path, "")
    assert runner.cli_version == "codex-cli 0.167.1"
    assert create_runner(CodexSettings(command=command), tmp_path, "").cli_version == "codex-cli 0.167.1"
    with raises(ConfigError, contains="0.170.0"):
        create_runner(CodexSettings(command=command, cli_version="0.170.0"), tmp_path, "")
    with raises(ConfigError, contains="not runnable"):
        create_runner(CodexSettings(command=(str(tmp_path / "missing"),), cli_version="0.167.1"), tmp_path, "")
