"""Version: commit the round's graded snapshot to the compiler's history (``<run_dir>/oot.git``).

The history holds exactly what was graded, round by round, outside the author's
reach. The architect tags a ``version-<n>`` with the experiment records when the
run stops (see :mod:`merlin.oot.repository.versions`).

It runs when the round is decided, in round order, so with background grading the history is the
same as in blocking mode: rounds the author ran after the stop are not committed.
"""

from __future__ import annotations

from dataclasses import dataclass

from merlin.agent.nodes.steps.base import RoundContext, StepResult
from merlin.oot.repository import versions


@dataclass(frozen=True)
class Version:
    name: str = "version"

    def run(self, ctx: RoundContext) -> StepResult:
        try:
            record = ctx.state.round(ctx.index)
        except KeyError:
            raise RuntimeError("Version needs a Record step before it") from None
        verdict = record.verdict_obj
        grade = "error" if verdict.error else ("pass" if verdict.passed else "fail")
        message = f"round {ctx.index:03d}: {grade} {verdict.n_passed}/{len(verdict.checks)} [{ctx.state.grant}]"
        tree = ctx.graded_path or ctx.config.workspace
        record.commit = versions.commit(ctx.run_dir / "oot.git", tree, message)
        ctx.state.save(ctx.run_dir)
        return None
