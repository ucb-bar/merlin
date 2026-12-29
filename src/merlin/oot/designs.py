"""Where a target's design lives: the directory with its ``spec/`` and ``sims/``.

An explicit ``--design`` is the only candidate. Otherwise ``$MERLIN_OOT_DESIGN`` (set for a grader
tier by the architect) comes first, then ``examples/designs/<target>`` in this Merlin checkout; a
reader takes the first candidate that has the file it needs.

Host bindings. A design's simulators and checks name config variables (``MERLIN_EXT_*`` and the
like) for where checkouts and builds live on a host. :func:`env` resolves one for a design: the
process environment wins, then ``<design>/.env`` (untracked; ``<design>/.env.example`` is the
tracked template listing every variable the design reads), then this checkout's root ``.env``
(shared host tools: chipyard, LLVM, Python environments).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from merlin.common.paths import read_dotenv, repo_root, target_env_name

ENV = "MERLIN_OOT_DESIGN"
DOTENV = ".env"
#: Where a variable came from, as :func:`lookup` reports it.
ORIGINS = ("environment", "design .env", "root .env")


def root() -> Path:
    """The designs shipped with Merlin: ``examples/designs``."""
    return repo_root() / "examples" / "designs"


def candidates(target: str, design: Path | None = None) -> list[Path]:
    if design is not None:
        path = Path(design)
        return [path, path.parent] if path.name == "spec" and (path / "sw.py").is_file() else [path]
    found = [Path(os.environ[ENV])] if os.environ.get(ENV) else []
    # The variable may name a design's spec views (sw.py, ...), as agent runs set it; the design is its parent.
    found += [d.parent for d in found if (d / "sw.py").is_file()]
    return [*found, root() / target]


def find(target: str, relative: str, design: Path | None = None) -> tuple[Path | None, list[Path]]:
    """The first candidate's ``relative`` path that exists, and every path looked at."""
    looked = [d / relative for d in candidates(target, design)]
    return next((p for p in looked if p.exists()), None), looked


def directory(target: str, design: Path | None = None) -> Path | None:
    """The first candidate design directory for ``target`` that exists, or None."""
    return next((d for d in candidates(target, design) if d.is_dir()), None)


def publication_paths(target: str, *, checkout: Path | None = None) -> tuple[Path, ...]:
    """Locations to mask during construction, including an explicitly configured archive."""
    root = checkout or repo_root()
    configured = env(target_env_name(target, "OOT_SOURCE"), directory(target))
    sibling = root.parent / f"{target.replace('_', '-')}-mlir"
    return (root / configured, sibling) if configured else (sibling,)


def constructing_compiler(environment=None) -> bool:
    """Include agent tools and evaluator subprocesses, including frozen grades."""
    env = os.environ if environment is None else environment
    return env.get("MERLIN_AGENT_AUTHORS_LOWERING") == "1" or bool(env.get("MERLIN_COMPILER_PROFILE"))


def backend_source(target: str, *, checkout: Path | None = None) -> Path:
    """Resolve a published compiler for standalone replay only."""
    if constructing_compiler():
        raise ValueError("compiler construction cannot load a published compiler")
    return publication_paths(target, checkout=checkout)[0]


@functools.lru_cache(maxsize=32)
def _dotenv(path: Path, mtime_ns: int) -> dict[str, str]:
    return read_dotenv(path)


def dotenv(path: Path) -> dict[str, str]:
    """The ``KEY=VALUE`` lines of one ``.env`` file (absent: empty), re-read when it changes."""
    try:
        return _dotenv(path, path.stat().st_mtime_ns)
    except OSError:
        return {}


def lookup(name: str, design: Path | None) -> tuple[str | None, str | None]:
    """(value, origin) of a config variable for ``design``: environment, ``<design>/.env``, root ``.env``.

    The origin is one of :data:`ORIGINS`, or None when no source sets the variable. An agent run names a design by
    its spec folder (see :func:`candidates`); the design's ``.env`` is then the one beside that folder.
    """
    if os.environ.get(name):
        return os.environ[name], ORIGINS[0]
    for folder in () if design is None else (Path(design), *([Path(design).parent] if (Path(design) / "sw.py").is_file() else [])):
        if value := dotenv(folder / DOTENV).get(name):
            return value, ORIGINS[1]
    if value := dotenv(repo_root() / DOTENV).get(name):
        return value, ORIGINS[2]
    return None, None


def env(name: str, design: Path | None) -> str | None:
    """The value of a config variable for ``design`` (see :func:`lookup`), or None."""
    return lookup(name, design)[0]


def shipped() -> list[Path]:
    """Every design under ``examples/designs``: a directory with a ``spec/`` description."""
    return sorted(p for p in root().iterdir() if (p / "spec").is_dir()) if root().is_dir() else []


__all__ = ["DOTENV", "ENV", "ORIGINS", "backend_source", "candidates", "directory", "dotenv", "env", "find",
           "constructing_compiler", "lookup", "publication_paths", "root", "shipped"]
