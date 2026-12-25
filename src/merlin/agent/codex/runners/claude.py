"""Run a turn with the Claude Code CLI: ``claude -p --output-format stream-json``.

The third front end beside ``exec`` and ``sdk``, selected with ``codex.runner = "claude"``. It reads
the same run-config section as the Codex runners, so a run names its model, effort, hidden paths and
tools once; ``codex.command`` is the ``claude`` binary. Its stream is reduced to the same
:class:`AgentEvent` model, so the loop, grading and accounting above it do not change.

Confinement, in place of a Codex permission profile:

- Bash runs in Claude Code's sandbox (bubblewrap and socat; ``failIfUnavailable`` makes a missing
  sandbox an error, never a silent fallback). Its filesystem denies reads of every hidden path and
  of Claude's and Codex's private files, allows writes only in the workspace, and blocks the network
  unless ``codex.network`` is true.
- The built-in file tools are outside that sandbox, so the same paths are denied to them by
  ``Read``/``Edit`` permission rules, and writes outside the workspace are refused.
- Nothing is approved interactively: a call that would need approval is denied. Only the listed
  tools are allowed; scheduling, messaging, remote and web tools are removed.
- No user, project or local settings, CLAUDE.md files, auto memory, hooks, slash commands or bundled
  skills are loaded, and the process gets a minimal environment.

The sandbox leaves zero-byte mount points for protected file names (``.env``, ``.gitmodules``,
``package.json`` ...) in the workspace; the runner removes the ones a turn created.

Accounting: ``modelUsage`` covers the lead and its subagents and, on a resumed session, the restored
spend, so it is the thread's running total; the turn's own usage is the difference, as for
``codex exec resume``. Cache reads and writes count as input, cache reads as cached input.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from merlin.agent.codex.events import AgentEvent, EventKind, Item, ItemKind, Usage
from merlin.agent.codex.runners.exec import KILL_GRACE_S, _terminate
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.transcript import TurnRecorder, clip
from merlin.agent.codex.turn import TurnOutcome, TurnRequest, TurnStatus, classify

# Built-in tools the agent may use without approval. Task is the subagent tool (Codex's helpers).
ALLOWED_TOOLS = ("Bash", "Read", "Edit", "Write", "NotebookEdit", "TodoWrite", "ToolSearch", "Task", "TaskStop")
# Tools removed from the model's list: nobody answers, schedules or watches in a loop, and the
# network is the sandbox's to grant.
DISALLOWED_TOOLS = (
    "CronCreate", "CronDelete", "CronList", "DesignSync", "ListAgents", "McpTaskCheck", "Monitor",
    "PushNotification", "RemoteTrigger", "ReportFindings", "ScheduleWakeup", "SendMessage", "Workflow",
    "WebFetch", "WebSearch", "AskUserQuestion", "EnterPlanMode", "ExitPlanMode", "EnterWorktree", "ExitWorktree",
)  # fmt: skip
# Zero-byte mount points the sandbox creates for protected names that do not exist yet.
SANDBOX_STUBS = (
    ".env", ".env.local", ".env.development", ".env.development.local", ".env.production",
    ".env.production.local", ".env.test", ".env.test.local", ".gitmodules", ".npmrc", ".yarnrc",
    ".yarnrc.yml", "bunfig.toml", "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock",
)  # fmt: skip
SANDBOX_STUB_DIRS = ("node_modules", ".claude")
# Variables passed to the claude process; everything else stays with the launcher.
# CLAUDE_ENV_FILE is sourced before each Bash command: ~/.bashrc can put another Python before the experiment's one.
PASSED_ENV = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "TZ", "CLAUDE_ENV_FILE", "AUTHOR_VENV")
QUIET_ENV = {
    "TERM": "dumb",
    "SHELL": "/bin/bash",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
    "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1",
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
}

_QUOTA_TEXT = re.compile(r"hit your (?:session |weekly |usage |opus |sonnet )?limit|usage limit|limit reached", re.I)
_RATE_TEXT = re.compile(r"\b429\b|\b529\b|rate.?limit|temporarily limiting|overloaded", re.I)
_TOOL_KINDS = {
    "Bash": ItemKind.COMMAND,
    "Edit": ItemKind.FILE_CHANGE,
    "Write": ItemKind.FILE_CHANGE,
    "NotebookEdit": ItemKind.FILE_CHANGE,
    "Task": ItemKind.COLLAB,
    "Agent": ItemKind.COLLAB,
    "TodoWrite": ItemKind.PLAN,
    "WebSearch": ItemKind.WEB_SEARCH,
    "WebFetch": ItemKind.WEB_SEARCH,
}


def claude_tmp_root() -> Path:
    """Where Claude Code keeps per-command state (``cwd-*`` files) that sandboxed Bash must write."""
    return Path(os.environ.get("CLAUDE_CODE_TMPDIR") or "/tmp") / f"claude-{os.getuid()}"


def hideable(paths) -> tuple[list[Path], list[Path]]:
    """Split hidden paths into those the sandbox can mask and those it must not.

    Masking Claude's temp root (or a directory containing it) makes every Bash call exit 1: the
    command runs, then writing its ``cwd-*`` file fails on the read-only mask.
    """
    root = claude_tmp_root()
    kept, dropped = [], []
    for path in dict.fromkeys(Path(p).resolve() for p in paths):
        (dropped if path == root or path in root.parents else kept).append(path)
    return kept, dropped


def private_claude_files(home: Path) -> list[Path]:
    """Claude's and Codex's credentials, transcripts and memory: never readable by the agent."""
    return [home / ".claude", home / ".claude.json", home / ".codex"]


def own_session_files(workspace: Path, home: Path) -> Path:
    """Where Claude Code saves the author's long command outputs, which it then tells the author to read."""
    return home / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(workspace.resolve()))


def _all_but(hidden: list[Path], kept: Path) -> list[Path]:
    """The hidden paths, with the ones above ``kept`` replaced by everything else in them: a deny rule has no exception."""
    paths = []
    for path in hidden:
        while path in kept.parents:
            step = path / kept.relative_to(path).parts[0]
            paths += sorted(child for child in path.iterdir() if child != step) if path.is_dir() else []
            path = step
        if path != kept:
            paths.append(path)
    return paths


def settings_document(settings: CodexSettings, workspace: Path, home: Path) -> dict[str, Any]:
    """The ``--settings`` JSON: the Bash sandbox and the file tools' permission rules."""
    hidden, _ = hideable((*settings.deny_read, *private_claude_files(home)))
    own = own_session_files(workspace, home)
    deny = ["WebFetch", "WebSearch"]
    for path in _all_but(hidden, own.resolve()):
        for tool in ("Read", "Edit"):
            deny += [f"{tool}(/{path})", f"{tool}(/{path}/**)"]
    allow = [t for t in ALLOWED_TOOLS if not (t in ("Task", "TaskStop") and settings.helpers == 0)]
    allow += [f"mcp__{s.name}__{t}" for s in settings.tools.mcp for t in s.tools] or []
    allow += [f"mcp__{s.name}" for s in settings.tools.mcp if not s.tools]
    network: dict[str, Any] = {"allowedDomains": ["*"]} if settings.network else {"allowedDomains": []}
    return {
        "disableAllHooks": True,
        "autoMemoryEnabled": False,
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "allowUnsandboxedCommands": False,
            "autoAllowBashIfSandboxed": True,
            "network": network,
            "filesystem": {"denyRead": [str(p) for p in hidden],
                           "allowRead": sorted({str(own), str(own.resolve())})},
        },
        "permissions": {
            "defaultMode": "acceptEdits",
            "blockWritesOutsideWorkingDirectories": settings.sandbox == "workspace-write",
            "allow": allow,
            "deny": deny,
        },
    }


def mcp_document(settings: CodexSettings) -> dict[str, Any] | None:
    if not settings.tools.mcp:
        return None
    servers = {}
    for s in settings.tools.mcp:
        servers[s.name] = {"type": "stdio", "command": s.command[0], "args": list(s.command[1:]), "env": dict(s.env)}
    return {"mcpServers": servers}


class ClaudeRunner:
    def __init__(self, settings: CodexSettings, workspace: Path, instructions: str, cli_version: str | None = None):
        if settings.config_overrides:
            raise ValueError("codex.config_overrides are Codex config keys; the claude runner takes none")
        if settings.tools.enable:
            raise ValueError(f"tools.enable switches are Codex features; the claude runner has none: {settings.tools.enable}")
        if settings.tools.skills:
            raise ValueError("tools.skills are Codex skills; the claude runner does not install them")
        self.settings = settings
        self.workspace = workspace
        self.instructions = instructions
        self.cli_version = cli_version
        self.home = Path(os.environ.get("HOME") or Path.home())

    # ---- argv and environment ---------------------------------------------------------------

    def build_argv(self, request: TurnRequest, files: Mapping[str, Path]) -> list[str]:
        s = self.settings
        argv = [*s.command, "-p", "--output-format", "stream-json", "--verbose"]
        if s.model:
            argv += ["--model", s.model]
        if s.effort:
            argv += ["--effort", s.effort]
        argv += ["--setting-sources", "", "--settings", str(files["settings"]), "--strict-mcp-config"]
        if "mcp" in files:
            argv += ["--mcp-config", str(files["mcp"])]
        argv += ["--disable-slash-commands", "--permission-mode", "acceptEdits", "--permission-prompts", "none"]
        disallowed = list(DISALLOWED_TOOLS) + (["Task", "TaskStop"] if s.helpers == 0 else [])
        argv += ["--disallowedTools", *disallowed]
        argv += ["--append-system-prompt-file", str(files["instructions"])]
        if request.output_schema is not None:
            argv += ["--json-schema", json.dumps(request.output_schema)]
        if request.thread_id is not None:
            argv += ["--resume", request.thread_id]
        return argv

    def environment(self) -> dict[str, str]:
        env = {k: os.environ[k] for k in PASSED_ENV if k in os.environ}
        env.update(QUIET_ENV)
        timeout_s = max((m.timeout_s for m in self.settings.tools.mcp), default=120.0)
        startup_s = max((m.startup_timeout_s for m in self.settings.tools.mcp), default=30.0)
        env["MCP_TOOL_TIMEOUT"] = str(int(timeout_s * 1000))
        env["MCP_TIMEOUT"] = str(int(startup_s * 1000))
        # Git stops at the workspace: no repository above it (a checkout holding Merlin) is discovered.
        env["GIT_CEILING_DIRECTORIES"] = str(self.workspace.resolve().parent)
        return env

    def _write_inputs(self, turn_dir: Path) -> dict[str, Path]:
        files = {"settings": turn_dir / "claude-settings.json", "instructions": turn_dir / "instructions.md"}
        files["settings"].write_text(json.dumps(settings_document(self.settings, self.workspace, self.home), indent=2))
        files["instructions"].write_text(self.instructions)
        own_session_files(self.workspace, self.home).mkdir(parents=True, exist_ok=True)
        mcp = mcp_document(self.settings)
        if mcp is not None:
            files["mcp"] = turn_dir / "claude-mcp.json"
            files["mcp"].write_text(json.dumps(mcp, indent=2))
        return files

    # ---- run ----------------------------------------------------------------------------------

    def run_turn(self, request: TurnRequest) -> TurnOutcome:
        turn_dir = request.turn_dir
        turn_dir.mkdir(parents=True, exist_ok=True)
        (turn_dir / "prompt.md").write_text(request.prompt)
        files = self._write_inputs(turn_dir)
        _, unmasked = hideable((*self.settings.deny_read, *private_claude_files(self.home)))
        if unmasked:
            (turn_dir / "hidden-paths-not-masked.json").write_text(json.dumps([str(p) for p in unmasked], indent=2))
        argv = self.build_argv(request, files)
        (turn_dir / "argv.json").write_text(json.dumps(argv, indent=2))
        before = _top_level(self.workspace)

        stream = ClaudeStream()
        thread_id = request.thread_id
        start = time.monotonic()
        with TurnRecorder(turn_dir) as rec, open(turn_dir / "stderr.log", "w") as stderr:
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=self.workspace,
                    env=self.environment(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    text=True,
                    start_new_session=True,
                )
            except OSError as exc:
                return TurnOutcome(TurnStatus.DID_NOT_RUN, thread_id, error=f"could not start claude: {exc}")

            def read_stdout() -> None:
                for line in proc.stdout:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        raw = json.loads(text)
                    except json.JSONDecodeError:
                        rec.raw(text)
                        continue
                    rec.raw(raw)
                    if isinstance(raw, dict):
                        for event in stream.feed(raw):
                            rec.event(event)

            reader = threading.Thread(target=read_stdout, daemon=True)
            reader.start()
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
                _terminate(proc)
            except BaseException:
                # Interrupted (SIGTERM raises SystemExit, Ctrl-C): claude runs in its own process
                # group, so stop it rather than leave it working in the workspace.
                _terminate(proc)
                remove_sandbox_stubs(self.workspace, before)
                raise
            reader.join(timeout=KILL_GRACE_S)
        removed = remove_sandbox_stubs(self.workspace, before)
        if removed:
            (turn_dir / "sandbox-stubs-removed.json").write_text(json.dumps(removed, indent=2))

        events = stream.events
        thread_id = stream.session_id or thread_id
        errors = [e.error for e in events if e.kind in (EventKind.TURN_FAILED, EventKind.ERROR) and e.error]
        if not events and proc.returncode not in (0, None) and not timed_out:
            errors.append(
                f"claude exited {proc.returncode}: {clip((turn_dir / 'stderr.log').read_text().strip(), 2000)}"
            )
        error = "\n".join(errors) or None
        completed = stream.result is not None and not stream.result.get("is_error") and (
            stream.result.get("subtype") == "success"
        )
        # A completed turn keeps its errors for the record (a retried API error, say) but is graded.
        judged = None if completed else error
        status, context = classify(events, completed=completed, timed_out=timed_out, error=judged,
                                   error_code=error_code(judged))  # fmt: skip
        thread_usage = stream.thread_usage()
        complete = True
        if thread_usage is None and stream.result is None and stream.streamed_usage() is not None:
            # Cut off (timeout, kill) before the result message: count the requests the stream showed,
            # as a lower bound, and carry the thread total forward so the next turn's difference holds.
            complete = False
            usage = stream.streamed_usage()
            thread_usage = (request.thread_usage + usage) if request.thread_usage is not None else (
                usage if request.thread_id is None else None)
        elif thread_usage is None:
            usage = None
        elif request.thread_id is None:
            usage = thread_usage
        elif request.thread_usage is not None:
            usage = thread_usage - request.thread_usage
        else:
            usage = None  # resumed without a known baseline: unknown, not the whole thread
        if stream.result is not None:
            (turn_dir / "claude-result.json").write_text(json.dumps(stream.result, indent=2))
        return TurnOutcome(
            status=status,
            thread_id=thread_id,
            events=events,
            final_message=stream.final_message(),
            usage=usage,
            thread_usage=thread_usage,
            error=error,
            context_exhausted=context,
            duration_s=time.monotonic() - start,
            tool_calls=stream.tool_calls(),
            helper_threads=stream.helpers,
            usage_complete=complete,
        )

    def close(self) -> None:
        pass


def error_code(error: str | None) -> str | None:
    """Codex's error codes for Claude's limit messages, so :func:`classify` reads them the same way."""
    if not error:
        return None
    if _QUOTA_TEXT.search(error):
        return "usageLimitExceeded"
    if _RATE_TEXT.search(error):
        return "rateLimitExceeded"
    return None


class ClaudeStream:
    """Reduces ``claude -p --output-format stream-json`` messages to :class:`AgentEvent`."""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []
        self.session_id: str | None = None
        self.result: dict[str, Any] | None = None
        self.helpers = 0
        self._pending: dict[str, dict[str, Any]] = {}
        self._counts: dict[str, int] = {}
        self._messages: list[str] = []
        # Per-request usage from assistant messages, by message id (one request may stream several
        # messages carrying the same usage): the fallback when a turn ends without a result message.
        self._requests: dict[str, Usage] = {}

    def feed(self, raw: Mapping[str, Any]) -> list[AgentEvent]:
        start = len(self.events)
        kind, subtype = raw.get("type"), raw.get("subtype")
        if kind == "system" and subtype == "init":
            self.session_id = raw.get("session_id") or self.session_id
            extra = {k: raw[k] for k in ("tools", "mcp_servers", "model", "permissionMode", "claude_code_version")
                     if k in raw}  # fmt: skip
            self.events.append(AgentEvent(EventKind.THREAD_STARTED, thread_id=self.session_id, extra=extra))
            self.events.append(AgentEvent(EventKind.TURN_STARTED))
        elif kind == "system" and subtype == "permission_denied":
            self.events.append(AgentEvent(EventKind.ITEM_COMPLETED, item=Item(
                id=str(raw.get("tool_use_id") or ""), kind=ItemKind.OTHER, raw_type="permission_denied",
                text=str(raw.get("tool_name") or ""), output=str(raw.get("decision_reason") or ""))))  # fmt: skip
        elif kind == "assistant":
            self._assistant(raw)
        elif kind == "user":
            self._user(raw)
        elif kind == "result":
            self.result = dict(raw)
            self.session_id = raw.get("session_id") or self.session_id
            if raw.get("subtype") == "success" and not raw.get("is_error"):
                self.events.append(AgentEvent(EventKind.TURN_COMPLETED, usage=self.thread_usage()))
            else:
                text = raw.get("result") if isinstance(raw.get("result"), str) else ""
                errors = raw.get("errors") if isinstance(raw.get("errors"), list) else []
                detail = "; ".join(str(e) for e in errors) or text or str(raw.get("subtype") or "error")
                status = raw.get("api_error_status")
                self.events.append(AgentEvent(EventKind.TURN_FAILED, error=f"{detail}" + (f" (HTTP {status})" if status else "")))
        return self.events[start:]

    def _assistant(self, raw: Mapping[str, Any]) -> None:
        message = raw.get("message") or {}
        helper = raw.get("parent_tool_use_id") is not None
        usage = message.get("usage")
        if isinstance(usage, Mapping) and message.get("id"):
            read = int(usage.get("cache_read_input_tokens") or 0)
            fresh = int(usage.get("input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0)
            self._requests[str(message["id"])] = Usage(input_tokens=fresh + read, cached_input_tokens=read,
                                                       output_tokens=int(usage.get("output_tokens") or 0))  # fmt: skip
        if raw.get("error"):
            content = message.get("content") or []
            text = " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            self.events.append(AgentEvent(EventKind.ERROR, error=f"{raw['error']}: {text}".strip()))
            return
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                self.events.append(AgentEvent(EventKind.ITEM_COMPLETED, item=Item(
                    id=str(message.get("id") or ""), kind=ItemKind.MESSAGE, raw_type="text", text=block["text"])))  # fmt: skip
                if not helper:
                    self._messages.append(block["text"])
            elif btype == "thinking" and block.get("thinking"):
                self.events.append(AgentEvent(EventKind.ITEM_COMPLETED, item=Item(
                    id=str(message.get("id") or ""), kind=ItemKind.REASONING, raw_type="thinking",
                    text=block["thinking"])))  # fmt: skip
            elif btype == "tool_use":
                name = str(block.get("name") or "")
                self._pending[str(block.get("id"))] = {"name": name, "input": block.get("input") or {}}
                count_as = _count_name(name)
                self._counts[count_as] = self._counts.get(count_as, 0) + 1
                if name in ("Task", "Agent") and not helper:
                    self.helpers += 1
                self.events.append(AgentEvent(EventKind.ITEM_STARTED, item=_item(str(block.get("id")), name,
                                                                                block.get("input") or {}, None)))  # fmt: skip

    def _user(self, raw: Mapping[str, Any]) -> None:
        content = (raw.get("message") or {}).get("content")
        if not isinstance(content, list):
            return
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            use_id = str(block.get("tool_use_id"))
            call = self._pending.pop(use_id, {"name": "", "input": {}})
            self.events.append(AgentEvent(EventKind.ITEM_COMPLETED, item=_item(use_id, call["name"], call["input"], block)))

    def thread_usage(self) -> Usage | None:
        """The session's running total from ``modelUsage`` (every model, subagents and restored spend)."""
        models = (self.result or {}).get("modelUsage")
        if not isinstance(models, Mapping) or not models:
            return None
        total = Usage()
        for data in models.values():
            if not isinstance(data, Mapping):
                continue
            read = int(data.get("cacheReadInputTokens") or 0)
            fresh = int(data.get("inputTokens") or 0) + int(data.get("cacheCreationInputTokens") or 0)
            total = total + Usage(input_tokens=fresh + read, cached_input_tokens=read,
                                  output_tokens=int(data.get("outputTokens") or 0),
                                  reasoning_output_tokens=int(data.get("thinkingTokens") or 0))  # fmt: skip
        return total

    def streamed_usage(self) -> Usage | None:
        """The sum of the requests seen in the stream: a lower bound.

        Input and cache counts are each request's own; output is the count stream-json records at the
        start of a message, far below the real output (the final count is only in the result message).
        A request cut off mid-stream is missing entirely.
        """
        if not self._requests:
            return None
        total = Usage()
        for usage in self._requests.values():
            total = total + usage
        return total

    def tool_calls(self) -> dict[str, int]:
        return dict(self._counts)

    def final_message(self) -> str | None:
        if self.result is not None:
            structured = self.result.get("structured_output")
            if structured is not None:
                return json.dumps(structured)
            if isinstance(self.result.get("result"), str) and self.result["result"].strip():
                return self.result["result"].strip()
        return self._messages[-1] if self._messages else None


def _count_name(name: str) -> str:
    """Count tools under Codex's names where they match (``shell``, ``apply_patch``, ``merlin.x``)."""
    if name.startswith("mcp__"):
        return ".".join(name.split("__")[1:])
    kind = _TOOL_KINDS.get(name)
    if kind is ItemKind.COMMAND:
        return "shell"
    if kind is ItemKind.FILE_CHANGE:
        return "apply_patch"
    if kind is ItemKind.COLLAB:
        return "spawn_agent"
    return name


def _item(use_id: str, name: str, args: Mapping[str, Any], result: Mapping[str, Any] | None) -> Item:
    output = ""
    if result is not None:
        body = result.get("content")
        if isinstance(body, list):
            output = "\n".join(str(b.get("text", "")) for b in body if isinstance(b, dict))
        elif body is not None:
            output = str(body)
    failed = bool(result and result.get("is_error"))
    if name.startswith("mcp__"):
        text = ".".join(name.split("__")[1:])
        command = f"{text} {json.dumps(args, sort_keys=True, default=str)}"
        return Item(use_id, ItemKind.TOOL_CALL, name, text=text, command=command, output=output,
                    exit_code=(1 if failed else 0) if result is not None else None)  # fmt: skip
    kind = _TOOL_KINDS.get(name, ItemKind.OTHER)
    command = str(args.get("command") or "") if kind is ItemKind.COMMAND else ""
    paths = tuple(str(args[k]) for k in ("file_path", "notebook_path") if args.get(k))
    text = "spawn_agent" if kind is ItemKind.COLLAB else (name if kind is ItemKind.OTHER else "")
    if kind is ItemKind.OTHER and paths:
        command = f"{name} {paths[0]}"
    return Item(use_id, kind, name, text=text, command=command, output=output, paths=paths,
                exit_code=(1 if failed else 0) if result is not None else None)  # fmt: skip


def _top_level(workspace: Path) -> set[str]:
    try:
        return {p.name for p in workspace.iterdir()}
    except OSError:
        return set()


def remove_sandbox_stubs(workspace: Path, before: set[str]) -> list[str]:
    """Remove the sandbox's empty mount points that appeared at the workspace root during a turn."""
    removed = []
    for name in sorted(_top_level(workspace) - before):
        path = workspace / name
        if name in SANDBOX_STUBS and path.is_file() and not path.is_symlink() and path.stat().st_size == 0:
            path.unlink()
            removed.append(name)
        elif name in SANDBOX_STUB_DIRS and path.is_dir() and not path.is_symlink() and _only_empty_dirs(path):
            shutil.rmtree(path)
            removed.append(name + "/")
    return removed


def _only_empty_dirs(root: Path) -> bool:
    return all(p.is_dir() and not p.is_symlink() for p in root.rglob("*"))


__all__ = ["ClaudeRunner", "ClaudeStream", "error_code", "remove_sandbox_stubs", "settings_document"]
