"""Deterministic author turns for the raw-matmul walkthrough."""

import json

from merlin.agent.codex import TurnOutcome, TurnStatus, Usage


class ScriptedAuthor:
    cli_version = None

    def __init__(self, workspace, before, after):
        self.workspace = workspace
        self.edits = iter(
            (
                (before, "continue"),
                (after, "done"),
            )
        )

    def run_turn(self, request):
        candidate, status = next(self.edits)
        (self.workspace / "kernel.py").write_text(candidate.read_text())
        (request.turn_dir / "prompt.md").write_text(request.prompt)
        report = json.dumps(
            {"status": status, "summary": "Scripted candidate", "next_steps": []}
        )
        usage = Usage()
        return TurnOutcome(
            TurnStatus.COMPLETED,
            "scripted-author",
            final_message=report,
            usage=usage,
            thread_usage=usage,
        )

    def close(self):
        pass
