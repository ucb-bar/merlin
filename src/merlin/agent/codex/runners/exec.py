"""Run a turn with the Codex CLI: ``codex exec --json`` or ``codex exec resume``.

The prompt goes in on stdin, so its exact bytes are kept as ``prompt.md`` rather
than mangled by argv quoting. The final message is constrained by
``--output-schema`` and written by ``-o``. Every stdout line is teed to disk
before it is parsed.

``codex exec resume`` accepts fewer options than ``exec`` (no ``-C``, ``--color``
or ``--sandbox``), so its argv is built separately rather than patched. The
child runs with ``cwd`` set to the workspace either way.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from merlin.agent.codex.accounting import metered_turns
from merlin.agent.codex.confined import codex_confined
from merlin.agent.codex.events import AgentEvent, EventKind, ItemKind, completed_items, count_tool_calls, from_exec_json
from merlin.agent.codex.helpers import add_helpers
from merlin.agent.codex.overrides import cli_flags, config_entries, toml_value
from merlin.agent.codex.sandbox import codex_home
from merlin.agent.codex.settings import CodexSettings
from merlin.agent.codex.transcript import TurnRecorder, clip, write_json
from merlin.agent.codex.turn import TurnOutcome, TurnRequest, TurnStatus, classify

KILL_GRACE_S = 10.0


class CodexExecRunner:
    def __init__(self, settings: CodexSettings, workspace: Path, instructions: str, cli_version: str | None = None):
        self.settings = settings
        self.workspace = workspace
        self.instructions = instructions
        self.cli_version = cli_version

    # ---- argv -----------------------------------------------------------------------------

    def _config_args(self, timeout_s: float) -> list[str]:
        s = self.settings
        args: list[str] = []
        if s.model:
            args += ["-m", s.model]
        if s.ignore_user_config:
            args.append("--ignore-user-config")
        if s.effort:
            args += ["-c", f"model_reasoning_effort={toml_value(s.effort)}"]
        # A permission profile (in config_entries), not --sandbox: that flag overrides profiles.
        args += cli_flags([("approval_policy", "never"), ("developer_instructions", self.instructions)])
        entries = config_entries(s)
        # The CLI starts a fresh broker for each turn, even on resume. Keep
        # volatile deadlines out of the fingerprint of a continuing thread.
        for key, table in entries:
            if key == "mcp_servers.merlin":
                table.setdefault("env", {})["MERLIN_TURN_DEADLINE"] = str(time.time() + timeout_s)
        args += cli_flags(entries)
        for override in s.config_overrides:
            args += ["-c", override]
        return args

    def build_argv(self, request: TurnRequest, final_path: Path, schema_path: Path | None = None) -> list[str]:
        common = ["--json", "--skip-git-repo-check", "-o", str(final_path)]
        if schema_path is not None:
            common += ["--output-schema", str(schema_path)]
        if request.thread_id is None:
            head = ["exec", *common, "--color", "never", "-C", str(self.workspace)]
            tail = ["-"]
        else:
            head = ["exec", "resume", *common]
            tail = [request.thread_id, "-"]
        return [*self.settings.command, *head, *self._config_args(request.timeout_s), *tail]

    # ---- run ------------------------------------------------------------------------------

    def run_turn(self, request: TurnRequest) -> TurnOutcome:
        turn_dir = request.turn_dir
        turn_dir.mkdir(parents=True, exist_ok=True)
        final_path = turn_dir / "final.json"
        schema_path = None
        if request.output_schema is not None:
            schema_path = turn_dir / "output.schema.json"
            schema_path.write_text(json.dumps(request.output_schema, indent=2))
        (turn_dir / "prompt.md").write_text(request.prompt)
        argv = self.build_argv(request, final_path, schema_path)
        (turn_dir / "argv.json").write_text(json.dumps(argv, indent=2))

        events: list[AgentEvent] = []
        thread_id = request.thread_id
        start = time.monotonic()
        started_at = time.time()  # helper session files are matched by wall-clock time
        with TurnRecorder(turn_dir) as rec, open(turn_dir / "stderr.log", "w") as stderr:
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=self.workspace,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    text=True,
                    start_new_session=True,
                )
            except OSError as exc:
                return TurnOutcome(TurnStatus.DID_NOT_RUN, thread_id, error=f"could not start codex: {exc}")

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
                    event = from_exec_json(raw) if isinstance(raw, dict) else None
                    if event is not None:
                        rec.event(event)
                        events.append(event)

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
                terminate(proc)
            reader.join(timeout=KILL_GRACE_S)

        for e in events:
            if e.kind is EventKind.THREAD_STARTED and e.thread_id:
                thread_id = e.thread_id
        completed = any(e.kind is EventKind.TURN_COMPLETED for e in events)
        errors = [e.error for e in events if e.kind in (EventKind.TURN_FAILED, EventKind.ERROR) and e.error]
        if not events and proc.returncode not in (0, None) and not timed_out:
            errors.append(
                f"codex exited {proc.returncode}: {clip((turn_dir / 'stderr.log').read_text().strip(), 2000)}"
            )
        error = "\n".join(errors) or None
        status, context = classify(events, completed=completed, timed_out=timed_out, error=error)
        # turn.completed carries the thread's running total, including earlier turns of a resumed thread.
        thread_usage = next((e.usage for e in reversed(events) if e.kind is EventKind.TURN_COMPLETED), None)
        if thread_usage is None or request.thread_id is None:
            usage = thread_usage
        elif request.thread_usage is not None:
            usage = thread_usage - request.thread_usage
        else:
            usage = None  # resumed without a known baseline: unknown, not the whole thread
        complete = usage is not None
        if thread_id:
            # Preserve the response counters with the turn, even if the machine
            # later removes its session logs. A worker total includes helpers,
            # while this receipt covers only the CLI thread.
            readings = metered_turns(codex_home(), thread_id)
            recent = [row for row in readings if row.started_at >= started_at]
            if len(recent) == 1:
                row = recent[0]
                if (thread_usage is None or row.total == thread_usage) and (usage is None or usage == row.usage):
                    write_json(turn_dir / "meter.json", {
                        "thread": thread_id,
                        "started_at": row.started_at,
                        "ended_at": row.ended_at,
                        "reconciled": row.reconciled,
                        "completed": row.completed,
                        "usage": row.usage.to_dict() if row.usage else None,
                        "responses": [{"timestamp": t, **d.to_dict()} for t, d in row.responses],
                    })
                    if usage is None:
                        usage = row.usage
                        thread_usage = row.total
                        complete = completed and row.completed and usage is not None
        outcome = TurnOutcome(
            usage_complete=complete,
            status=status,
            thread_id=thread_id,
            events=events,
            final_message=_final_message(final_path, events),
            usage=usage,
            thread_usage=thread_usage,
            error=error,
            context_exhausted=context,
            duration_s=time.monotonic() - start,
            tool_calls=count_tool_calls(completed_items(events)),
        )
        if self.settings.helpers:
            # Helpers die with the process, so everything they did falls in this turn.
            add_helpers(outcome, codex_home(), started_at)
        return outcome

    def confined(self, argv: Sequence[str]) -> str:
        proc = codex_confined(self.settings, self.workspace, argv)
        proc.check_returncode()
        return proc.stdout

    def close(self) -> None:
        pass


def terminate(proc: subprocess.Popen) -> None:
    """Stop codex and every command it spawned (they share its process group)."""
    for sig, wait in ((signal.SIGTERM, KILL_GRACE_S), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _final_message(final_path: Path, events: list[AgentEvent]) -> str | None:
    if final_path.is_file():
        text = final_path.read_text().strip()
        if text:
            return text
    messages = [
        e.item.text for e in events if e.kind is EventKind.ITEM_COMPLETED and e.item and e.item.kind is ItemKind.MESSAGE
    ]
    return messages[-1] if messages else None
