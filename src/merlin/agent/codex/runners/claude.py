"""Run a turn with Claude Code: ``claude -p`` with the same sandbox rules as the Codex runners.

Claude Code confines its file tools to the workspace and the task's input directories (``--restricted``,
``--add-dir``) and runs shell commands in its own sandbox, which hides ``deny_read`` and has no network. No tool can
change an input directory. The broker is an MCP server outside that sandbox, as with Codex. The author never sees the
user's settings, memories or skills.

Checked against Claude Code 2.1.357.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from merlin.agent.codex.confined import TIMEOUT_S
from merlin.agent.codex.events import AgentEvent, EventKind, Item, ItemKind, Usage, completed_items, count_tool_calls
from merlin.agent.codex.runners.exec import KILL_GRACE_S, terminate
from merlin.agent.codex.runners.one_command import model_asking_for
from merlin.agent.codex.sandbox import codex_home, private_codex_files
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.transcript import TurnRecorder, clip
from merlin.agent.codex.turn import TurnOutcome, TurnRequest, TurnStatus, classify
from merlin.agent.codex.version import binary

# Claude Code asks for approval of a path it cannot resolve before the command runs, and nobody can approve here.
PATHS = "Write each path outside the workspace in full in a shell command. One held in a variable is refused."
# What an agent command may see of the launcher's environment, as Codex's "core" policy.
CORE_ENV = ("HOME", "LANG", "LC_ALL", "LOGNAME", "PATH", "SHELL", "TERM", "TMPDIR", "USER")


def claude_home() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


class ClaudeRunner:
    def __init__(self, settings: CodexSettings, workspace: Path, instructions: str, cli_version: str | None = None):
        self.settings = settings
        self.workspace = workspace
        self.instructions = instructions
        self.cli_version = cli_version

    def sandbox(self) -> dict[str, Any]:
        s = self.settings
        denied = [*s.deny_read, claude_home(), *private_codex_files(codex_home())]
        return {"permissions": {"deny": ["Agent(model:*)", *(f"Edit(/{p}/**)" for p in self._inputs)]}, "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {"denyRead": [str(p.resolve()) for p in denied],
                           "denyWrite": [str(p) for p in ([] if self._writes else [self.workspace]) + self._inputs]},
            "network": {"allowedDomains": ["*"] if s.network else []},
        }}  # fmt: skip

    def helper_limit(self, turn_dir: Path) -> dict[str, Any]:
        """A hook that lets the turn start ``helpers`` agents in all. Each start takes one directory of ``turn_dir``."""
        limit, taken = self.settings.helpers, shlex.quote(str(turn_dir.resolve() / "helper-"))
        command = (f"for i in $(seq {limit}); do mkdir {taken}$i 2>/dev/null && exit 0; done; "
                   f"echo 'This turn has started all of its {limit} helpers. Do the work yourself.' >&2; exit 2")
        return {"hooks": {"PreToolUse": [{"matcher": "Agent", "hooks": [{"type": "command", "command": command}]}]}}

    def mcp_config(self, timeout_s: float) -> dict[str, Any]:
        servers = {}
        for server in self.settings.tools.mcp:
            command, args = server.command[0], list(server.command[1:])
            if server.cwd is not None:
                command, args = "env", ["-C", str(server.cwd), command, *args]
            servers[server.name] = {"command": command, "args": args, "env": dict(server.env)}
            if server.name == "merlin":
                servers[server.name]["env"]["MERLIN_TURN_DEADLINE"] = str(time.time() + timeout_s)
        return {"mcpServers": servers}

    @property
    def _inputs(self) -> list[Path]:
        return [p.resolve() for p in self.settings.read if p.is_dir()]

    @property
    def _writes(self) -> bool:
        return self.settings.sandbox == "workspace-write"

    def build_argv(self, request: TurnRequest, settings_path: Path, mcp_path: Path) -> list[str]:
        s = self.settings
        tools = ["Bash", "Read", *(["Edit", "Write"] if self._writes else []), *(["Agent"] if s.helpers else [])]
        allowed = [f"mcp__{m.name}__{tool}" for m in s.tools.mcp for tool in m.tools]
        allowed += [f"mcp__{m.name}" for m in s.tools.mcp if not m.tools]
        argv = [
            *binary(s), "-p", "--output-format", "stream-json", "--verbose",
            "--restricted", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
            "--permission-mode", "acceptEdits", "--permission-prompts", "none",
            "--settings", str(settings_path), "--mcp-config", str(mcp_path),
            "--tools", ",".join(tools), "--append-system-prompt", f"{self.instructions}\n\n{PATHS}".strip(),
        ]  # fmt: skip
        if self._inputs:
            argv += ["--add-dir", *map(str, self._inputs)]
        if allowed:
            argv += ["--allowedTools", ",".join(allowed)]
        if s.model:
            argv += ["--model", s.model]
        if s.effort:
            argv += ["--effort", s.effort]
        if request.output_schema is not None:
            argv += ["--json-schema", json.dumps(request.output_schema)]
        if request.thread_id is not None:
            argv += ["--resume", request.thread_id]
        return argv

    def _env(self) -> dict[str, str]:
        env = {k: os.environ[k] for k in (*CORE_ENV, "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_TMPDIR") if k in os.environ}
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        if self.settings.tools.mcp:
            env["MCP_TIMEOUT"] = str(int(1000 * max(m.startup_timeout_s for m in self.settings.tools.mcp)))
            env["MCP_TOOL_TIMEOUT"] = str(int(1000 * max(m.timeout_s for m in self.settings.tools.mcp)))
        return env

    def run_turn(self, request: TurnRequest) -> TurnOutcome:
        turn_dir = request.turn_dir
        turn_dir.mkdir(parents=True, exist_ok=True)
        settings_path, mcp_path = turn_dir / "settings.json", turn_dir / "mcp.json"
        settings_path.write_text(json.dumps(self.sandbox() | self.helper_limit(turn_dir), indent=2))
        mcp_path.write_text(json.dumps(self.mcp_config(request.timeout_s), indent=2))
        (turn_dir / "prompt.md").write_text(request.prompt)
        argv = self.build_argv(request, settings_path, mcp_path)
        (turn_dir / "argv.json").write_text(json.dumps(argv, indent=2))

        events: list[AgentEvent] = []
        results: list[dict[str, Any]] = []
        reader = _Events()
        start = time.monotonic()
        with TurnRecorder(turn_dir) as rec, open(turn_dir / "stderr.log", "w") as stderr:
            try:
                proc = subprocess.Popen(argv, cwd=self.workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=stderr, text=True, start_new_session=True, env=self._env())  # fmt: skip
            except OSError as exc:
                return TurnOutcome(TurnStatus.DID_NOT_RUN, request.thread_id, error=f"could not start claude: {exc}")

            def read_stdout() -> None:
                for line in proc.stdout:
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError:
                        rec.raw(line.strip())
                        continue
                    rec.raw(raw)
                    if raw.get("type") == "result":
                        results.append(raw)
                    for event in reader.read(raw):
                        rec.event(event)
                        events.append(event)

            thread = threading.Thread(target=read_stdout, daemon=True)
            thread.start()
            try:
                proc.stdin.write(request.prompt)
                proc.stdin.close()
            except BrokenPipeError:
                pass
            timed_out = False
            try:
                proc.wait(timeout=request.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                terminate(proc)
            thread.join(timeout=KILL_GRACE_S)

        result = results[-1] if results else {}
        failed = next((e for e in reversed(events) if e.kind is EventKind.TURN_FAILED), None)
        error = failed.error if failed else None
        if not results and not timed_out:
            error = f"claude exited {proc.returncode}: {clip((turn_dir / 'stderr.log').read_text().strip(), 2000)}"
        status, context = classify(events, completed=bool(results) and failed is None, timed_out=timed_out, error=error,
                                   error_code=failed.error_code if failed else None)  # fmt: skip
        usage = _usage(result)
        structured = result.get("structured_output")
        messages = [i.text for i in completed_items(events) if i.kind is ItemKind.MESSAGE]
        return TurnOutcome(
            status=status,
            thread_id=reader.session_id or request.thread_id,
            events=events,
            final_message=json.dumps(structured) if structured is not None else messages[-1] if messages else None,
            usage=usage,
            thread_usage=usage + request.thread_usage if usage and request.thread_usage else usage,
            error=error,
            context_exhausted=context,
            duration_s=time.monotonic() - start,
            tool_calls=count_tool_calls(completed_items(events)),
            helper_threads=(result.get("subagent_stats") or {}).get("spawned", 0),
            usage_complete=usage is not None,
        )

    def confined(self, argv: Sequence[str]) -> str:
        with tempfile.TemporaryDirectory() as home, model_asking_for(shlex.join(argv)) as url:
            settings_path, mcp_path = Path(home) / "settings.json", Path(home) / "mcp.json"
            settings = self.sandbox()
            settings["permissions"]["allow"] = ["Bash"]  # The sandbox still holds it.
            settings_path.write_text(json.dumps(settings))
            mcp_path.write_text(json.dumps({"mcpServers": {}}))
            env = self._env() | {"CLAUDE_CONFIG_DIR": home, "ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": "local"}
            request = TurnRequest("Run the command.", None, Path(home), TIMEOUT_S)
            proc = subprocess.run(self.build_argv(request, settings_path, mcp_path), cwd=self.workspace, env=env,
                                  input=request.prompt, capture_output=True, text=True, timeout=TIMEOUT_S, check=True)  # fmt: skip
        reader = _Events()
        events = [e for line in proc.stdout.splitlines() if line.startswith("{") for e in reader.read(json.loads(line))]
        return "\n".join(item.output for item in completed_items(events) if item.kind is ItemKind.COMMAND)

    def close(self) -> None:
        pass


class _Events:
    """``stream-json`` lines as :class:`AgentEvent`; a tool call completes when its result arrives."""

    def __init__(self) -> None:
        self.session_id: str | None = None
        self._open: dict[str, Item] = {}
        self._limit: str | None = None

    def read(self, raw: Mapping[str, Any]) -> Iterator[AgentEvent]:
        kind = raw.get("type")
        if kind == "system" and raw.get("subtype") == "init":
            if self.session_id is None:
                self.session_id = raw["session_id"]
                yield AgentEvent(EventKind.THREAD_STARTED, thread_id=self.session_id)
        elif kind == "assistant":
            for block in raw["message"]["content"]:
                if block["type"] == "text":
                    item = Item(raw["message"]["id"], ItemKind.MESSAGE, "text", text=block["text"])
                    yield AgentEvent(EventKind.ITEM_COMPLETED, item=item)
                elif block["type"] == "tool_use":
                    item = self._open[block["id"]] = _tool_item(block)
                    yield AgentEvent(EventKind.ITEM_STARTED, item=item)
        elif kind == "user" and isinstance(raw["message"]["content"], list):
            for block in raw["message"]["content"]:
                if block["type"] == "tool_result" and (item := self._open.pop(block["tool_use_id"], None)):
                    done = {**vars(item), "output": _text(block.get("content")), "exit_code": int(bool(block.get("is_error")))}
                    yield AgentEvent(EventKind.ITEM_COMPLETED, item=Item(**done))
        elif kind == "rate_limit_event" and raw["rate_limit_info"]["status"] == "rejected":
            self._limit = "usageLimitExceeded"
        elif kind == "result":
            if raw.get("is_error"):
                error = str(raw.get("result") or raw.get("errors") or raw.get("subtype"))
                yield AgentEvent(EventKind.TURN_FAILED, usage=_usage(raw), error=error, error_code=self._limit)
            else:
                yield AgentEvent(EventKind.TURN_COMPLETED, usage=_usage(raw))


def _tool_item(block: Mapping[str, Any]) -> Item:
    name, args = block["name"], block["input"]
    if name == "Bash":
        return Item(block["id"], ItemKind.COMMAND, name, command=str(args.get("command", "")))
    if name in ("Edit", "Write"):
        return Item(block["id"], ItemKind.FILE_CHANGE, name, paths=(str(args.get("file_path", "")),))
    if name == "Agent":
        return Item(block["id"], ItemKind.COLLAB, name, text="spawn_agent")
    text = ".".join(name.removeprefix("mcp__").split("__", 1)) if name.startswith("mcp__") else name
    return Item(block["id"], ItemKind.TOOL_CALL, name, text=text, command=f"{text} {json.dumps(args, sort_keys=True)}")


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, Mapping))
    return str(content or "")


def _usage(result: Mapping[str, Any]) -> Usage | None:
    """Every model's tokens in this turn, helpers included. Claude reports cached input apart; Codex nests it."""
    models = (result.get("modelUsage") or {}).values()
    if not models:
        return None
    cached = sum(m["cacheReadInputTokens"] for m in models)
    fresh = sum(m["inputTokens"] + m["cacheCreationInputTokens"] for m in models)
    return Usage(fresh + cached, cached, sum(m["outputTokens"] for m in models),
                 sum(m.get("thinkingTokens", 0) for m in models))  # fmt: skip


__all__ = ["ClaudeRunner"]
