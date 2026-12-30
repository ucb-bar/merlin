"""The Merlin broker: an MCP server that runs granted Merlin actions for the agent.

Codex starts it outside the command sandbox (``python -m merlin.agent.nodes.tools.broker``),
so the agent can use Merlin without being able to read or import Merlin's source.
It serves only the actions of the tools named in ``--tools`` and checks every
path argument before Merlin sees it:

- a ``path`` argument may not lie inside a ``--deny`` path (the same paths the agent cannot read);
- an ``out`` argument must lie inside the workspace;
- a parameter the run binds (``--bind TOOL.PARAM=PATH``, from ``task.tool_inputs``) may not be
  given at all: the broker supplies it, it is absent from the schema the agent sees, and an action
  that produces it is not served. Bound paths are hidden from the agent, so they are exempt from
  the ``--deny`` check, and they are replaced by ``<param>`` in what the agent reads back.

Each action runs the tool's own ``merlin`` command group in-process, with its
output captured, and every call is appended to the ``--log`` JSONL file. A ``background``
action called with ``wait: false`` runs as a job instead (at most ``--jobs`` at once, the rest
queued; :mod:`merlin.agent.nodes.tools.jobs`), and the tool's ``_status`` / ``_result`` actions
report on it. Everything the session writes goes under one scratch directory
(``$MERLIN_AGENT_SCRATCH``), which is removed, with any job still running, when the session ends:
stdin closes or the broker receives SIGTERM.
The protocol is newline-delimited JSON-RPC over stdio, as Codex expects.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import shutil
import signal
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools import TOOLS
from merlin.agent.nodes.tools import jobs as background
from merlin.agent.nodes.tools.base import WAIT, Action, ToolSpec
from merlin.common import cpu_pool

OUTPUT_CAP = 20_000


class Refused(ValueError):
    pass


class Broker:
    def __init__(
        self,
        tools: list[ToolSpec],
        workspace: Path,
        deny: list[Path],
        log: Path | None,
        bindings: Mapping[str, Mapping[str, Path]] | None = None,
        *,
        job_limit: int = background.DEFAULT_LIMIT,
        scratch: Path | None = None,
        team_slot: Path | None = None,
    ):
        self.workspace = workspace.resolve()
        self.deadline = float(os.environ.get("MERLIN_TURN_DEADLINE", "0"))
        self.job_limit, self.scratch = job_limit, scratch
        self.team_slot = team_slot
        self._team_seen = None
        self._jobs: background.Jobs | None = None
        self.deny = [p.resolve() for p in deny]
        self.log = log
        if log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
        # Only the served tools' bindings: a tool the grant lacks gets nothing injected.
        served = {t.name for t in tools}
        self.bindings = {
            tool: {param: Path(path).resolve() for param, path in params.items()}
            for tool, params in (bindings or {}).items()
            if tool in served and params
        }
        self.actions: dict[str, tuple[ToolSpec, Action]] = {
            a.name: (t, a) for t in tools for a in t.served(
                set(self.bindings.get(t.name, {})) | ({"_team"} if self.team_slot else set())
            )
        }
        self.experts = []
        if catalog := self.bindings.get("cca", {}).get("expert_catalog"):
            from merlin.tools.cca.api import expert_ids

            self.experts = expert_ids(catalog)

    def _schema(self, tool: ToolSpec, action: Action) -> dict[str, Any]:
        bound = self.bound(tool, action)
        schema = action.input_schema(bound)
        if "expert_catalog" in bound:
            schema["properties"].pop("expert", None)
            schema["properties"]["expert_id"]["enum"] = self.experts
            if action.name != "cca_schedule" and "expert_id" not in schema["required"]:
                schema["required"].append("expert_id")
        return schema

    def bound(self, tool: ToolSpec, action: Action) -> dict[str, Path]:
        """The parameters of ``action`` the run supplies."""
        if action.name == "oot_compare" and "schedule_products" in self.actions:
            return {"schedule_design": self.bindings["schedule"]["design"]}
        names = {p.name for p in action.params}
        return {k: v for k, v in self.bindings.get(tool.name, {}).items() if k in names}

    @property
    def jobs(self) -> background.Jobs:
        """This session's background jobs, started on first use, at the session's CPU class (default CHECK)."""
        if self._jobs is None:
            root = (self.scratch / "jobs") if self.scratch else background.session_scratch()
            self._jobs = background.Jobs(root, self.job_limit, priority=cpu.priority(cpu_pool.CHECK))
        return self._jobs

    def close(self) -> None:
        """End the session: kill running jobs and remove everything it wrote."""
        if self._jobs is not None:
            self._jobs.close()
            if self.log is not None:
                self._record_replays()
            self._jobs = None
        if self.scratch is not None:
            shutil.rmtree(self.scratch, ignore_errors=True)

    def _record_replays(self):
        """Record background work once per session, independently of author polling."""
        end = time.time()
        rows = []
        for job in self._jobs.jobs.values():
            if job.tool != "development":
                continue
            start = job.started
            rows.append({
                "job": job.id, "submitted": job.submitted, "started": start, "finished": job.finished,
                "queued_s": max(0., (start or end) - job.submitted),
                "running_s": max(0., (job.finished or end) - start) if start is not None else 0.,
                "exit_code": job.exit_code, "collected": job.collected, "speculative": job.speculative,
            })
        if rows:
            with self.log.with_suffix(".development.jsonl").open("a") as stream:
                stream.write(json.dumps({"end": end, "jobs": rows}) + "\n")

    # ---- policy ---------------------------------------------------------------------------

    def _checked(self, action: Action, arguments: dict[str, Any], bound: Mapping[str, Path] = {}) -> dict[str, Any]:
        given = sorted(set(arguments) & (set(bound) | set(action.bound_only)))
        if given:
            raise Refused(f"{', '.join(given)}: supplied by the run; leave {'it' if len(given) == 1 else 'them'} out")
        if "expert_catalog" in bound and ("expert" in arguments or arguments.get("expert_id") not in self.experts):
            raise Refused("choose an expert_id from the pinned catalog and omit expert")
        out = dict(arguments)
        for p in action.params:
            value = arguments.get(p.name)
            if value is None or p.kind not in ("path", "out"):
                continue
            path = (self.workspace / str(value)).resolve()
            if any(path == d or d in path.parents for d in self.deny):
                raise Refused(f"{p.name}={value}: this path is not readable in this run")
            workspace_only = p.kind == "out" or (p.name == "repo" and action.workspace_repo)
            if workspace_only and path != self.workspace and self.workspace not in path.parents:
                what = "outputs" if p.kind == "out" else p.name
                raise Refused(f"{p.name}={value}: {what} must stay inside the workspace")
            out[p.name] = str(path)
        # Injected after the checks: the broker reads bound inputs although the agent cannot.
        out.update({name: str(path) for name, path in bound.items()})
        if action.workspace_repo and not out.get("repo"):
            out["repo"] = str(self.workspace)
        return out

    def _redacted(self, text: str, bound: Mapping[str, Path]) -> str:
        """Avoid suggesting inaccessible filesystem paths in tool replies."""
        replacements = {str(path): "<private>" for path in self.deny}
        replacements.update({str(path): f"<{name}>" for name, path in bound.items()})
        for path in sorted(replacements, key=len, reverse=True):
            # Match the audit's path boundary, including Markdown backticks.
            # A diagnostic copied verbatim into an experiment must be safe to log.
            chunks = text.split(path)
            if len(chunks) > 1:
                text = chunks[0] + "".join(
                    (path if tail and (tail[0].isalnum() or tail[0] in "_.-") else replacements[path]) + tail
                    for tail in chunks[1:]
                )
        return text

    # ---- calls ----------------------------------------------------------------------------

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Run one action. Returns (text, is_error)."""
        start = time.monotonic()
        record: dict[str, Any] = {"t": time.time(), "action": name, "arguments": arguments}
        try:
            tool, action = self.actions[name]
        except KeyError:
            return self._log(record, start, f"unknown action {name}", True, refused=True)
        if action.job:
            return self._job_call(record, start, tool, action, arguments)
        bound = self.bound(tool, action)
        arguments = dict(arguments)
        # Checking the author's own emitted order does not require a workload-matched expert.
        # An explicit catalog still goes through the override check.
        if name == "cca_schedule" and not {"expert_id", "expert_catalog"}.intersection(arguments):
            bound.pop("expert_catalog", None)
        wait = arguments.pop(WAIT.name, True) if action.background else True
        try:
            checked = self._checked(action, arguments, bound)
            argv = action.argv(checked)
            # Only the granted library can supply transformation-specific advice.
            if name == "development_witness" and "transformations_list" in self.actions:
                argv.append("--library")
        except (Refused, ValueError) as exc:
            return self._log(record, start, f"refused: {exc}", True, refused=True)
        record["argv"] = argv
        if bound:
            record["bound"] = sorted(bound)
        if action.detached or wait is not None and not wait:
            return self._submit(record, start, tool, action, checked, bound)
        evidence: dict[str, Any] = {}
        if action.records_evidence:
            code, output = _run(tool, argv, evidence=evidence)
        else:
            code, output = _run(tool, argv)
        if code == 0 and evidence:
            record["evidence"] = evidence
        output = self._redacted(output, bound)
        return self._log(record, start, output or f"(exit {code}, no output)", code != 0, exit_code=code)

    def _submit(self, record, start, tool: ToolSpec, action: Action, checked: dict[str, Any], bound) -> tuple[str, bool]:
        """Queue ``action`` as a background job on a snapshot of its repository; reply with the job id."""
        if "repo" in bound:  # a snapshot would copy a hidden input where the agent can read it
            return self._log(record, start, "refused: the run supplies this repository; call with wait=true", True,
                             refused=True)  # fmt: skip
        repo = Path(checked.get("repo") or self.workspace)
        what = " ".join(f"{k}={v}" for k, v in sorted(checked.items()) if k != "repo" and k not in bound)
        if (action.name == "development_replay" and self.team_slot and self.job_limit > 1
                and repo == self.workspace and not checked.get("out") and not checked.get("inspect_transfers")):
            from merlin.agent.nodes.tools import checkpoint

            try:
                batch = checkpoint.submit(self, tool, {}, requested=checked["case"])
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                return self._log(record, start, self._redacted(f"could not replay: {exc}", bound), True)
            primary, *followers = batch["jobs"]
            record.update(job=primary["job"], checkpoint=batch)
            reply = {**self.jobs.status(primary["job"]), "snapshot": batch["snapshot"],
                     "also_submitted": followers, "note": batch["note"]}
            if "knob" in primary:
                reply["control"] = primary
            return self._log(record, start, json.dumps(reply, indent=1), False)
        try:
            job = self.jobs.submit(tool.name, repo, lambda snap: action.argv({**checked, "repo": str(snap)}),
                                   f"{action.name} {what}".strip())  # fmt: skip
        except (OSError, RuntimeError) as exc:
            return self._log(record, start, f"error: could not submit: {exc}", True)
        record["job"] = job.id
        owner = "oot" if tool.name == "ablation" else tool.name
        note = (f"Job submitted. You can keep working. Use {owner}_status to check the queue and {owner}_result to collect the result. "
                "Jobs end with this turn.")
        return self._log(record, start, json.dumps({**self.jobs.status(job.id), "note": note}, indent=1), False)

    def _job_call(self, record, start, tool: ToolSpec, action: Action, arguments: dict[str, Any]) -> tuple[str, bool]:
        """``<tool>_status`` and ``<tool>_result``: answered from this session's jobs."""
        unknown = set(arguments) - {p.name for p in action.params}
        if unknown:
            return self._log(record, start, f"refused: unknown arguments: {', '.join(sorted(unknown))}", True,
                             refused=True)  # fmt: skip
        job = arguments.get("job")
        if action.job == "team":
            from merlin.agent.coordination import exchange

            try:
                update = exchange(self.team_slot, **arguments)
            except ValueError as exc:
                return self._log(record, start, f"refused: {exc}", True, refused=True)
            except OSError:
                return self._log(record, start, "Team status temporarily unavailable", True)
            self._team_seen = update
            return self._log(record, start, json.dumps(update), False)
        if self.deadline and action.job in {"results", "result"}:
            wait = arguments.get("wait_s", 60)
            if type(wait) is int and 0 <= wait <= background.MAX_WAIT_S:
                remaining = max(0, int(self.deadline - time.time()) - 30)
                arguments = {**arguments, "wait_s": min(wait, remaining)}
        if action.job == "checkpoint":
            from merlin.agent.nodes.tools import checkpoint

            try:
                batch = checkpoint.submit(self, tool, arguments)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "check the compiler and development assignment"
                return self._log(record, start, self._redacted(f"refused: {reason}", self.bindings[tool.name]),
                                 True, refused=True)
            record["checkpoint"] = batch
            return self._log(record, start, json.dumps(batch), False)
        try:
            if action.job == "results":
                from merlin.agent.nodes.tools.checkpoint import collect

                text = json.dumps(collect(self.jobs, arguments))
                error = False
            elif action.job == "result":
                if not job:
                    return self._log(record, start, "refused: missing required argument 'job'", True, refused=True)
                text, error = self.jobs.result(str(job), float(arguments.get("wait_s", 60)))
            else:
                status = self.jobs.status(str(job) if job else None)
                if not job and action.name == "development_status" and (root := os.getenv("MERLIN_DEVELOPMENT_PROGRESS")):
                    from merlin.agent.nodes.steps.brief import provisional
                    from merlin.oot.grading.diagnostics import failures

                    if diagnostics := failures(Path(root)):
                        status["failures"] = diagnostics

                    for marker in sorted(Path(root).glob("*/progress/pending"), reverse=True):
                        try:
                            directory = marker.parent.parent
                            rows = provisional(directory, marker.read_text())
                            if rows and marker.exists():
                                status["provisional"] = {"round": int(directory.name), "passing_cases": rows}
                                break
                        except (ValueError, OSError):
                            continue
                text, error = json.dumps(status, indent=1), False
        except KeyError as exc:
            text, error = str(exc.args[0]), True
        except (TypeError, ValueError) as exc:
            text, error = f"refused: {exc}", True
        return self._log(record, start, self._redacted(text, self.bindings.get(tool.name, {})), error)

    def _log(self, record: dict[str, Any], start: float, text: str, error: bool, **extra: Any) -> tuple[str, bool]:
        # Keep the paired verdict even when the author collected it from a background job.
        if not error and record["action"] in ("oot_compare", "oot_result"):
            payload = text.partition("\n")[2] if text.startswith("job ablation-") else text
            try:
                result = json.loads(payload)
            except ValueError:
                result = None
            if isinstance(result, dict) and {"decision", "pass", "cycles"} <= result.keys():
                record["comparison"] = result
        if len(text) > OUTPUT_CAP:
            text = text[: OUTPUT_CAP // 2] + "\n...[output elided]...\n" + text[-OUTPUT_CAP // 2 :]
        if self.log is not None:
            record.update(extra, error=error, duration_s=round(time.monotonic() - start, 3))
            with self.log.open("a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        return text, error

    # ---- MCP ------------------------------------------------------------------------------

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        mid, method = message.get("id"), message.get("method")
        if mid is None:  # a notification
            return None
        params = message.get("params") or {}
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "merlin", "version": "1"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {
                "tools": [
                    {"name": a.name, "description": a.summary, "inputSchema": self._schema(t, a)}
                    for t, a in self.actions.values()
                ]
            }
        elif method == "tools/call":
            text, error = self.call(str(params.get("name")), dict(params.get("arguments") or {}))
            result = {"content": [{"type": "text", "text": text}], "isError": error}
            if "development_team" in self.actions and params.get("name") != "development_team":
                from merlin.agent.coordination import exchange

                with contextlib.suppress(OSError, ValueError):
                    update = exchange(self.team_slot)
                    if update != self._team_seen:
                        self._team_seen = update
                        if update["peers"] or update.get("integration", {}).get("changes"):
                            result["content"].append({"type": "text", "text": "Team update " + json.dumps(update)})
            if self.deadline:
                remaining = max(0, int(self.deadline - time.time()))
                if remaining <= 60:
                    result["content"].append({
                        "type": "text",
                        "text": f"At most {remaining} s left in this turn. Finish and report now. "
                                "Pending tool jobs end with the turn.",
                    })
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def serve(self, stdin=sys.stdin, stdout=sys.stdout) -> None:
        for line in stdin:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            reply = self.handle(message)
            if reply is not None:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()


def _run(tool: ToolSpec, argv: list[str], *, evidence: dict | None = None) -> tuple[int, str]:
    """Run ``merlin <group> argv`` in-process with stdout and stderr captured."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        try:
            module = importlib.import_module(tool.module)
            parser = argparse.ArgumentParser(prog=f"merlin {tool.name}")
            if hasattr(module, "configure"):
                module.configure(parser)
            else:
                module.register(parser.add_subparsers(dest="command", required=True))
            args = parser.parse_args(argv)
            args.broker_evidence = evidence
            code = int(args.func(args) or 0)
        except SystemExit as exc:
            if exc.code is None:
                code = 0
            elif isinstance(exc.code, int):
                code = exc.code
            else:
                print(exc.code, file=sys.stderr)
                code = 1
        except Exception:  # noqa: BLE001 - report the tool's failure to the agent, keep serving
            traceback.print_exc(limit=5)
            code = 1
    return code, buffer.getvalue().strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m merlin.agent.nodes.tools.broker")
    parser.add_argument("--tools", required=True, help="comma-separated tool names to serve")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--team-slot", type=Path)
    parser.add_argument("--deny", type=Path, action="append", default=[])
    parser.add_argument("--log", type=Path)
    parser.add_argument("--jobs", type=int, default=background.DEFAULT_LIMIT, help="background jobs run at once")
    parser.add_argument(
        "--bind", action="append", default=[], metavar="TOOL.PARAM=PATH", help="an input the run supplies"
    )
    args = parser.parse_args(argv)
    names = [n for n in args.tools.split(",") if n]
    unknown = [n for n in names if n not in TOOLS]
    if unknown:
        parser.error(f"unknown tools: {', '.join(unknown)}")
    bindings: dict[str, dict[str, Path]] = {}
    for item in args.bind:
        key, sep, path = item.partition("=")
        tool, dot, param = key.partition(".")
        if not (sep and dot and path) or tool not in names or param not in TOOLS[tool].bindable():
            parser.error(f"--bind {item}: expected TOOL.PARAM=PATH for an input of a served tool")
        bindings.setdefault(tool, {})[param] = Path(path)
    # Tools that run the agent's code under bubblewrap hide the same paths the agent cannot read.
    os.environ["MERLIN_LOOP_DENY"] = os.pathsep.join(str(p.resolve()) for p in args.deny)
    # Every file the session writes (outputs the agent reads back, job snapshots) lives here until it ends.
    scratch = background.session_scratch()
    os.environ[background.SCRATCH_ENV] = str(scratch)
    broker = Broker([TOOLS[n] for n in names], args.workspace, args.deny, args.log, bindings,
                    job_limit=args.jobs, scratch=scratch, team_slot=args.team_slot)  # fmt: skip
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # Codex ending the session: clean up first
    try:
        broker.serve()
    finally:
        broker.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
