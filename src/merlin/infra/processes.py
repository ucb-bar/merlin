"""Run external programs with a logged transcript and explicit failure."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path


class ToolError(RuntimeError):
    """An external program exited unsuccessfully."""


@dataclass(frozen=True)
class Completed:
    argv: tuple[str, ...]
    returncode: int
    output: str


def run(argv, *, log: Path | None = None, timeout: float | None = None, check: bool = True) -> Completed:
    """Run ``argv`` with stdout and stderr merged; write the transcript to ``log`` when given."""
    argv = tuple(str(a) for a in argv)
    proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if log is not None:
        log.write_text(f"$ {shlex.join(argv)}\n{proc.stdout}")
    if check and proc.returncode != 0:
        where = f"; see {log}" if log is not None else f":\n{proc.stdout[-2000:]}"
        raise ToolError(f"{Path(argv[0]).name} exited with {proc.returncode}{where}")
    return Completed(argv, proc.returncode, proc.stdout)
