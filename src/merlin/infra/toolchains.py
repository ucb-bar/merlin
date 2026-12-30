"""Explicit selection and identity of external tools.

A tool is taken from an explicit path, then from ``MERLIN_<NAME>`` (``llvm-objdump`` reads
``MERLIN_LLVM_OBJDUMP``), then from ``PATH``. Nothing else is searched, so the selected binary is
always the one the caller or the environment named.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from merlin.infra.processes import run


class ToolNotFound(LookupError):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    path: Path

    def version(self) -> str:
        """The tool's own ``--version`` report, condensed to one line."""
        out = run([self.path, "--version"], check=False).output
        return "; ".join(line.strip() for line in out.splitlines() if line.strip())


def env_var(name: str) -> str:
    return "MERLIN_" + name.upper().replace("-", "_")


def resolve(name: str, explicit: str | Path | None = None) -> Tool:
    candidate = explicit or os.environ.get(env_var(name)) or shutil.which(name)
    if not candidate:
        raise ToolNotFound(f"{name} not found: pass its path or set {env_var(name)}")
    path = Path(candidate)
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise ToolNotFound(f"{name} is not an executable file: {path}")
    return Tool(name, path)
