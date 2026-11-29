"""Snapshot: copy the workspace after the turn, so the grade reflects exactly what the turn left behind.

Large files are hard links to the Merlin cache's objects (:func:`merlin.common.cache.copy_tree`): a
round that leaves a 2 GB file unchanged adds nothing to the run's size.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass

from merlin.agent.nodes.steps.base import RoundContext, StepResult
from merlin.common import cache

IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache")


@dataclass(frozen=True)
class Snapshot:
    name: str = "snapshot"

    def run(self, ctx: RoundContext) -> StepResult:
        if not ctx.config.snapshot:
            ctx.graded_path = ctx.config.workspace
            return None
        dst = ctx.round_dir / "snapshot"
        if dst.exists():
            shutil.rmtree(dst)
        cache.copy_tree(ctx.config.workspace, dst, ignore=IGNORE)
        ctx.graded_path = dst
        return None
