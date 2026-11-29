"""The round brief: the loop's memory, handed to the agent at the start of each round.

It is rebuilt from the recorded rounds every time, so it never drifts from what
was actually graded. It holds the progress table, the checks failing now, the
checks that used to pass (regressions), and the agent's own last report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from merlin.agent import prompts
from merlin.agent.codex.transcript import clip
from merlin.agent.state import RunState

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext

MAX_FAILURES = 12
DETAIL_CAP = 1200


def build(state: RunState, hidden: frozenset[str] = frozenset()) -> str | None:
    """The feedback brief. Checks of ``hidden`` tiers are counted, never named or detailed."""
    if not state.rounds:
        return seed_brief(state.seed, hidden) if state.seed else None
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
    summary = "\n".join(line for line in v.summary.splitlines() if line.split(":", 1)[0] not in hidden)
    if summary:
        lines += ["", "## Grader summary", "", summary]
    failing = [c for c in v.failing() if c.name.split("/", 1)[0] not in hidden]
    withheld = [c for c in v.failing() if c.name.split("/", 1)[0] in hidden]
    if withheld:
        lines += ["", f"{len(withheld)} check(s) of hidden tiers fail; their names and details are withheld."]
    if failing:
        lines += ["", f"## Failing checks after round {last.index}", ""]
        for c in failing[:MAX_FAILURES]:
            lines.append(f"- `{c.name}`" + (f": {clip(c.detail, DETAIL_CAP)}" if c.detail else ""))
        if len(failing) > MAX_FAILURES:
            lines.append(f"- ... and {len(failing) - MAX_FAILURES} more")

    regressed = [name for name in _regressions(state) if name.split("/", 1)[0] not in hidden]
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


def seed_brief(seed: dict, hidden: frozenset[str] = frozenset()) -> str:
    """The first brief of a seeded run: where it starts, and the seed's grade before round 0."""
    from merlin.agent.nodes.steps.grade import Verdict

    verdict = Verdict.from_dict(seed["verdict"])
    if verdict.error:
        grade = "The grader could not score it (grader error)."
    else:
        state = "passed" if verdict.passed else "failed"
        grade = f"It {state} {verdict.n_passed}/{len(verdict.checks)} checks."
        failing = [c for c in verdict.failing() if c.name.split("/", 1)[0] not in hidden][:MAX_FAILURES]
        if failing:
            lines = [f"- `{c.name}`" + (f": {clip(c.detail, DETAIL_CAP)}" if c.detail else "") for c in failing]
            grade += "\n\n" + "\n".join(lines)
    text = prompts.render("turns/seed", source=seed["source"], commit=seed["commit"][:12], grade=grade)
    return text + "\n"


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
        ctx.brief = build(ctx.state, frozenset(t.name for t in ctx.config.tiers if t.hidden))
        if ctx.brief:
            ctx.round_dir.mkdir(parents=True, exist_ok=True)
            (ctx.round_dir / "brief.md").write_text(ctx.brief)
