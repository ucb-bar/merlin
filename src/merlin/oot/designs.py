"""Where a target's design lives: the directory with its ``spec/``, ``sims/`` and ``rtl-checks.json``.

An explicit ``--design`` is the only candidate. Otherwise ``$MERLIN_OOT_DESIGN`` (set for a grader
tier by the architect) comes first, then ``examples/designs/<target>`` in this Merlin checkout; a
reader takes the first candidate that has the file it needs.
"""

from __future__ import annotations

import os
from pathlib import Path

from merlin.common.paths import repo_root

ENV = "MERLIN_OOT_DESIGN"


def root() -> Path:
    """The designs shipped with Merlin: ``examples/designs``."""
    return repo_root() / "examples" / "designs"


def candidates(target: str, design: Path | None = None) -> list[Path]:
    if design is not None:
        return [Path(design)]
    found = [Path(os.environ[ENV])] if os.environ.get(ENV) else []
    return [*found, root() / target]


def find(target: str, relative: str, design: Path | None = None) -> tuple[Path | None, list[Path]]:
    """The first candidate's ``relative`` path that exists, and every path looked at."""
    looked = [d / relative for d in candidates(target, design)]
    return next((p for p in looked if p.exists()), None), looked


def shipped() -> list[Path]:
    """Every design under ``examples/designs``: a directory with a ``spec/`` description."""
    return sorted(p for p in root().iterdir() if (p / "spec").is_dir()) if root().is_dir() else []


__all__ = ["ENV", "candidates", "find", "root", "shipped"]
