"""Engines that execute a linked harness ELF: ``merlin oot run --engine NAME``.

Every engine has a *fidelity*, which says what its cycle counts mean:

``functional``   the ISA's semantics only; cycles are not a timing measurement (Spike)
``approximate``  a timing model applied to the executed instructions (Annotated Spike)
``rtl``          the elaborated RTL, cycle by cycle (Verilator, gsim)
``fpga``         the RTL on an FPGA, with that platform's memory system (FireSim)

Cycle counts compare only within one fidelity and one engine build; graders report
both with every measurement.

An engine executes jobs in batches of ``batch``. A local engine runs one process per
job; a remote one may pack several ELFs into one submission. For each job it fills
the job's outcome from the harness's output (:func:`read_result`) and may add
``profile`` measurements the engine reports beyond the cycle count (busy cycles per
unit, instruction classes, a trace file).

Engines register themselves by name; :func:`get` returns one and :func:`names` lists them.
Each engine build is pinned by ``pins/<engine>.json`` (:mod:`merlin.oot.engines.pins`): an
engine whose installed build differs from its pin refuses to grade unless run unpinned.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from merlin.oot.run import Tools

FIDELITIES = ("functional", "approximate", "rtl", "fpga")
MARKER = "merlin-oot-run"


class ToolsMissing(RuntimeError):
    """The RISC-V toolchain, riscv-tests or an engine is not available on this host."""


@dataclass
class Job:
    """One linked ELF to execute; ``outcome`` (a ``merlin.oot.run.Outcome``) is filled in place."""

    elf: Path
    dest: Path
    target: str
    outcome: Any
    isa: str | None = None
    # The run accepts a build that differs from its pin (an engine that learns its build while running checks this).
    unpinned: bool = False


class Engine:
    name: ClassVar[str]
    fidelity: ClassVar[str]
    batch: ClassVar[int] = 1

    def command(self, tools: Tools, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        """The command that runs ``elf``; raises ToolsMissing when this host lacks the engine."""
        raise NotImplementedError

    def execute(self, tools: Tools, jobs: list[Job], timeout_s: float) -> None:
        for job in jobs:
            self.run_one(tools, job, timeout_s)

    def run_one(self, tools: Tools, job: Job, timeout_s: float) -> None:
        outcome = job.outcome
        try:
            command = self.command(tools, job.elf, job.target, isa=job.isa)
            proc = subprocess.run(command, cwd=job.dest, capture_output=True, text=True, timeout=timeout_s,
                                  stdin=subprocess.DEVNULL)  # fmt: skip
        except subprocess.TimeoutExpired:
            outcome.detail = f"{self.name}: timed out after {timeout_s:.0f}s"
            return
        log = proc.stdout + proc.stderr
        (job.dest / f"{self.name}.log").write_text(log)
        outcome.passed, outcome.cycles, outcome.detail = read_result(log, proc.returncode, self.name)
        outcome.profile.update(self.profile(job, log))

    def profile(self, job: Job, log: str) -> dict[str, Any]:
        """Measurements beyond the harness's cycle count, from the engine's output."""
        return {}

    # ---- pinning (merlin.oot.engines.pins) ----

    def binaries(self, tools: Tools | None, target: str) -> dict[str, Path]:
        """The files this engine runs for ``target``, keyed as in its pin (the target or ``"*"``).

        A key left out is found the way the pin says (its ``env`` and ``path``). Raises
        ToolsMissing when this host lacks the engine.
        """
        return {}

    def check_remote(self, remote: dict[str, Any], target: str) -> list[str]:
        """Why the remote platform differs from the pin's ``remote`` identifiers; empty when it matches.

        For an engine with no local binary (FireSim): it asks the platform what it would run.
        """
        return [f"{self.name} cannot compare its remote pin with the platform"]

    def observed_build(self, tools: Tools | None, target: str) -> dict[str, Any]:
        """Build settings read from this host's installation, merged into the pin by ``--repin``."""
        return {}


def read_result(log: str, returncode: int, engine: str = "engine") -> tuple[bool, int | None, str]:
    """(passed, cycles, detail) from the harness's output and the engine's exit status."""
    found = re.search(rf"{MARKER} cycles=(\d+) mismatches=(\d+)", log)
    if found is None:
        tail = " | ".join(line.strip() for line in log.strip().splitlines()[-3:])
        return False, None, f"{engine} exit {returncode} with no result (a trap, hang or crash): {tail}"
    cycles, bad = int(found.group(1)), int(found.group(2))
    if bad:
        first = re.search(rf"{MARKER} first mismatch: (.*)", log)
        return False, cycles, f"{bad} output elements wrong; first: {first.group(1).strip() if first else '?'}"
    if returncode != 0:
        return False, cycles, f"{engine} exit {returncode} after a correct result"
    return True, cycles, f"{cycles} cycles"


_REGISTRY: dict[str, Engine] = {}


def register(engine: Engine) -> Engine:
    if engine.fidelity not in FIDELITIES:
        raise ValueError(f"engine {engine.name}: fidelity {engine.fidelity!r} is not one of {FIDELITIES}")
    _REGISTRY[engine.name] = engine
    return engine


def get(name: str) -> Engine:
    if name not in _REGISTRY:
        raise ValueError(f"engine {name!r} is not one of {names()}")
    return _REGISTRY[name]


def names() -> tuple[str, ...]:
    return tuple(_REGISTRY)


# One line per engine module; each registers its engines on import.
# isort: off
from merlin.oot.engines import local  # noqa: E402,F401  (spike and verilator)
from merlin.oot.engines import gsim  # noqa: E402,F401
from merlin.oot.engines import spike_timing  # noqa: E402,F401
from merlin.oot.engines import firesim  # noqa: E402,F401  (final tiers only)
# isort: on

__all__ = ["FIDELITIES", "MARKER", "Engine", "Job", "ToolsMissing", "get", "names", "read_result", "register"]
