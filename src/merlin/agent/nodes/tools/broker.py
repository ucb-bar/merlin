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
output captured, and every call is appended to the ``--log`` JSONL file.
The protocol is newline-delimited JSON-RPC over stdio, as Codex expects.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from merlin.agent.nodes.tools import TOOLS
from merlin.agent.nodes.tools.base import Action, ToolSpec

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
    ):
        self.workspace = workspace.resolve()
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
            a.name: (t, a) for t in tools for a in t.served(self.bindings.get(t.name, {}))
        }

    def bound(self, tool: ToolSpec, action: Action) -> dict[str, Path]:
        """The parameters of ``action`` the run supplies."""
        names = {p.name for p in action.params}
        return {k: v for k, v in self.bindings.get(tool.name, {}).items() if k in names}

    # ---- policy ---------------------------------------------------------------------------

    def _checked(self, action: Action, arguments: dict[str, Any], bound: Mapping[str, Path] = {}) -> dict[str, Any]:
        given = sorted(set(arguments) & set(bound))
        if given:
            raise Refused(f"{', '.join(given)}: supplied by the run; leave {'it' if len(given) == 1 else 'them'} out")
        out = dict(arguments)
        for p in action.params:
            value = arguments.get(p.name)
            if value is None or p.kind not in ("path", "out"):
                continue
            path = (self.workspace / str(value)).resolve()
            if any(path == d or d in path.parents for d in self.deny):
                raise Refused(f"{p.name}={value}: this path is not readable in this run")
            if p.kind == "out" and not (path == self.workspace or self.workspace in path.parents):
                raise Refused(f"{p.name}={value}: outputs must stay inside the workspace")
            out[p.name] = str(path)
        # Injected after the checks: the broker reads bound inputs although the agent cannot.
        out.update({name: str(path) for name, path in bound.items()})
        return out

    def _redacted(self, text: str, bound: Mapping[str, Path]) -> str:
        """The agent never reads where bound inputs live (naming a hidden path fails the audit)."""
        for name, path in sorted(bound.items(), key=lambda item: -len(str(item[1]))):
            text = text.replace(str(path), f"<{name}>")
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
        bound = self.bound(tool, action)
        try:
            argv = action.argv(self._checked(action, arguments, bound))
        except (Refused, ValueError) as exc:
            return self._log(record, start, f"refused: {exc}", True, refused=True)
        record["argv"] = argv
        if bound:
            record["bound"] = sorted(bound)
        code, output = _run(tool, argv)
        output = self._redacted(output, bound)
        return self._log(record, start, output or f"(exit {code}, no output)", code != 0, exit_code=code)

    def _log(self, record: dict[str, Any], start: float, text: str, error: bool, **extra: Any) -> tuple[str, bool]:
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
                    {"name": a.name, "description": a.summary, "inputSchema": a.input_schema(self.bound(t, a))}
                    for t, a in self.actions.values()
                ]
            }
        elif method == "tools/call":
            text, error = self.call(str(params.get("name")), dict(params.get("arguments") or {}))
            result = {"content": [{"type": "text", "text": text}], "isError": error}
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


def _run(tool: ToolSpec, argv: list[str]) -> tuple[int, str]:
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
            code = int(args.func(args) or 0)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
        except Exception:  # noqa: BLE001 - report the tool's failure to the agent, keep serving
            traceback.print_exc(limit=5)
            code = 1
    return code, buffer.getvalue().strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m merlin.agent.nodes.tools.broker")
    parser.add_argument("--tools", required=True, help="comma-separated tool names to serve")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--deny", type=Path, action="append", default=[])
    parser.add_argument("--log", type=Path)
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
    # Tools that run the agent's code under codex sandbox hide the same paths the agent cannot read.
    os.environ["MERLIN_LOOP_DENY"] = os.pathsep.join(str(p.resolve()) for p in args.deny)
    Broker([TOOLS[n] for n in names], args.workspace, args.deny, args.log, bindings).serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
