"""A scripted stand-in for Codex, shared by the architect tests."""

import json
from pathlib import Path

from merlin.agent.codex import AgentEvent, EventKind, TurnOutcome, Usage
from merlin.agent.codex.events import normalize_item

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "agent" / "requantize" / "run.json"

KERNEL = "def requantize(acc, scale, zero_point):\n    return [max(-128, min(127, {})) for a in acc]\n"
WRONG = KERNEL.format("round(a * scale)")  # ignores the zero point: fails a public check
TRUNCATES = KERNEL.format("int(a * scale) + zero_point")  # passes the public tier, fails the final one
RIGHT = KERNEL.format("round(a * scale) + zero_point")


def report(status="continue"):
    return json.dumps({"status": status, "summary": f"said {status}", "next_steps": []})


def review(verdict="revise", *findings):
    return json.dumps({"verdict": verdict, "summary": "reviewed", "findings": list(findings)})


class ScriptedRunner:
    """Each step is (kernel source or None, status, final message, *commands); the source is written first.

    ``tool_calls`` gives each turn's tool counts, in order (none once it runs out).
    """

    def __init__(self, workspace, steps, thread="T", tool_calls=()):
        self.workspace, self.steps, self.thread, self.requests = workspace, list(steps), thread, []
        self.tool_calls = list(tool_calls)
        self.closed = False

    def run_turn(self, request):
        self.requests.append(request)
        source, status, message, *commands = self.steps.pop(0)
        events = []
        if source is not None:
            (self.workspace / "kernel.py").write_text(source)
            item = {"id": "e", "type": "file_change", "changes": [{"path": "kernel.py"}]}
            events.append(AgentEvent(EventKind.ITEM_COMPLETED, item=normalize_item(item)))
        for command in commands:
            item = {"id": "c", "type": "command_execution", "command": command}
            events.append(AgentEvent(EventKind.ITEM_COMPLETED, item=normalize_item(item)))
        usage = Usage(100, 40, 10, 0) if status.graded else None
        total = (request.thread_usage or Usage()) + usage if usage else None
        calls = self.tool_calls.pop(0) if self.tool_calls else {}
        thread = request.thread_id or self.thread
        return TurnOutcome(status, thread, events, message, usage, total, duration_s=1.0, tool_calls=calls)

    def close(self):
        self.closed = True
