"""The round brief: the loop's memory, handed to the agent at the start of each round.

It is rebuilt from the recorded rounds every time, so it never drifts from what
was actually graded. It holds the progress table, the checks failing now, the
checks that used to pass (regressions), and the agent's own last report. Final
tiers never appear: they run only after the run stops.

Two additions do not come from the rounds:

- an operator notice: ``<run_dir>/notice.md``, if present, is appended once and
  then moved into the round directory, which records that it was delivered;
- the ``unused-tools`` feedback treatment (``experiment.feedback``): the granted
  Merlin tools the author did not call last round.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from merlin.agent import prompts
from merlin.agent.codex.transcript import clip
from merlin.agent.state import RunState

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext

MAX_FAILURES = 12
DETAIL_CAP = 1200
NOTICE = "notice.md"


def build(state: RunState) -> str | None:
    """The feedback brief from the recorded rounds (or the seed's grade before round 0)."""
    if not state.rounds:
        return seed_brief(state.seed) if state.seed else None
    lines = ["# Grading feedback", "", "| round | passed | checks | score | top tier |", "|---|---|---|---|---|"]
    for r in state.rounds:
        v = r.verdict_obj
        status = "error" if v.error else ("yes" if v.passed else "no")
        lines.append(
            f"| {r.index} | {status} | {v.n_passed}/{len(v.checks)} | "
            f"{'' if v.score is None else f'{v.score:.3g}'} | {v.tier or '-'} |"
        )

    last = state.rounds[-1]
    v = last.verdict_obj
    if v.error:
        # Grader failures are infrastructure problems; their detail may name hidden paths.
        lines += ["", "The last grade could not be computed. Treat the earlier feedback as current."]
    if v.summary:
        lines += ["", "## Grader summary", "", v.summary]
    failing = v.failing()
    if failing:
        lines += ["", f"## Failing checks after round {last.index}", ""]
        lines += _check_lines(failing)

    regressed = _regressions(state)
    if regressed:
        lines += ["", "## Regressions", "", "These passed in an earlier round and fail now:", ""]
        lines += [f"- `{name}`" for name in regressed]

    report = last.report or {}
    if report.get("summary"):
        lines += ["", "## Your last report", "", str(report["summary"])]
        steps = report.get("next_steps") or []
        lines += [f"- {s}" for s in steps]
    review = last.notes.get("reviewer") or {}
    if review.get("findings"):
        lines += ["", "## Reviewer findings", ""]
        lines += [f"- {clip(str(f), DETAIL_CAP)}" for f in review["findings"][:MAX_FAILURES]]
    if last.turn_status == "timed_out":
        lines += [
            "",
            "Your last turn hit the time limit. Your edits were kept; finish them before starting anything new.",
        ]
    return "\n".join(lines) + "\n"


def seed_brief(seed: dict) -> str:
    """The first brief of a seeded run: where it starts, and the seed's grade before round 0."""
    from merlin.agent.nodes.steps.grade import Verdict

    verdict = Verdict.from_dict(seed["verdict"])
    if verdict.error:
        grade = "The grader could not score it (grader error)."
    else:
        state = "passed" if verdict.passed else "failed"
        grade = f"It {state} {verdict.n_passed}/{len(verdict.checks)} checks."
        failing = verdict.failing()
        if failing:
            grade += "\n\n" + "\n".join(_check_lines(failing))
    text = prompts.render("turns/seed", source=seed["source"], commit=seed["commit"][:12], grade=grade)
    return text + "\n"


def unused_tools(state: RunState, tools: Mapping[str, tuple[str, ...]]) -> str | None:
    """The ``unused-tools`` treatment: granted Merlin tools with no call last round, or None."""
    if not state.rounds or not tools:
        return None
    calls = state.rounds[-1].tool_calls
    # A call may be counted under the tool, its action, or a qualified name such as merlin.cca_lift.
    called = set(calls) | {re.split(r"\.|__", name)[-1] for name in calls}
    unused = [name for name, actions in tools.items() if name not in called and not called & set(actions)]
    if not unused:
        return None
    names = ", ".join(f"`{name}`" for name in unused)
    return f"## Tools you did not use\n\nGranted Merlin tools you did not call last round: {names}.\n"


def take_notice(run_dir: Path, round_dir: Path) -> str | None:
    """Move ``<run_dir>/notice.md`` into the round directory and return the round's notice section.

    The notice is moved, not copied, so it reaches exactly one round; a retried round
    reads it back from its own directory.
    """
    pending, kept = run_dir / NOTICE, round_dir / NOTICE
    if pending.is_file():
        text = pending.read_text().strip()
        if kept.is_file():  # a second notice while the round was retried
            text = kept.read_text().strip() + "\n\n" + text
        round_dir.mkdir(parents=True, exist_ok=True)
        kept.write_text(text + "\n")
        pending.unlink()
    if not kept.is_file() or not kept.read_text().strip():
        return None
    return f"## Note from the operator\n\n{kept.read_text().strip()}\n"


def _check_lines(failing) -> list[str]:
    lines = [f"- `{c.name}`" + (f": {clip(c.detail, DETAIL_CAP)}" if c.detail else "") for c in failing[:MAX_FAILURES]]
    if len(failing) > MAX_FAILURES:
        lines.append(f"- ... and {len(failing) - MAX_FAILURES} more")
    return lines


def _regressions(state: RunState) -> list[str]:
    if len(state.rounds) < 2:
        return []
    ever_passed = {c.name for r in state.rounds[:-1] for c in r.verdict_obj.checks if c.passed}
    return [c.name for c in state.rounds[-1].verdict_obj.failing() if c.name in ever_passed]


@dataclass(frozen=True)
class Brief:
    """Rebuild the feedback brief from the recorded rounds and keep a copy in the round directory."""

    name: str = "brief"

    def run(self, ctx: RoundContext) -> None:
        parts = [build(ctx.state)]
        if "unused-tools" in ctx.config.experiment.feedback:
            parts.append(unused_tools(ctx.state, ctx.merlin_tools))
        parts.append(take_notice(ctx.run_dir, ctx.round_dir))
        ctx.brief = "\n".join(p for p in parts if p) or None
        if ctx.brief:
            ctx.round_dir.mkdir(parents=True, exist_ok=True)
            (ctx.round_dir / "brief.md").write_text(ctx.brief)
