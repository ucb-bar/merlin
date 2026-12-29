"""The engine interface every driver implements, the fidelity levels and the drivers' registry.

An *engine* is one simulator option a design declares (:mod:`merlin.oot.engines.declarations`)
run by the generic *driver* its declaration names. The driver knows how a kind of simulator is
invoked (Spike, a chipyard RTL harness, gsim, Annotated Spike, FireSim); everything that ties it
to a target (which binaries, plusargs, memory map, bitstream) comes from the declaration.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Timer
from typing import TYPE_CHECKING, Any, ClassVar

from merlin.common import cpu_pool
from merlin.infra import phase_usage

if TYPE_CHECKING:
    from merlin.oot.engines.declarations import Option
    from merlin.runtime.toolchain import Tools

#: What an engine's cycle counts mean, cheapest first; a design's ``sims/<level>.json`` per level.
FIDELITIES = ("functional", "cycle-approx", "cycle-accurate", "fpga-sim")
MARKER = "merlin-oot-run"
#: The harness exits with this status, and prints nothing, when the program overran its stack.
STACK_OVERRUN_EXIT = 3
#: How much of an engine's report file a profile keeps.
REPORT_CHARS = 4000


class ToolsMissing(RuntimeError):
    """The RISC-V toolchain, riscv-tests or an engine is not available on this host."""


class NotMeasured(ValueError):
    """The clock stopped a simulator before it gave a result: a slow simulation and a program that hangs look the same."""

    def __init__(self, name: str, seconds: float):
        super().__init__(f"not measured: {name} reached the {seconds:g}s time limit with no result (a slow "
                         "simulation, or a program that never returns)")  # fmt: skip


@contextmanager
def watchdog(process: subprocess.Popen, seconds: float, name: str) -> Iterator[None]:
    """Kill ``process`` when the block ends or after ``seconds``, whichever is first; the clock raises NotMeasured."""
    expired = Event()

    def stop():
        if process.poll() is None:
            expired.set()
            process.kill()

    timer = Timer(seconds, stop)
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()
        if process.poll() is None:
            process.kill()
        if expired.is_set():
            raise NotMeasured(name, seconds)


@dataclass
class Outcome:
    program: str
    family: str
    shape: dict[str, int]
    # None: not measured, because the clock stopped a simulator first (NotMeasured). Never a pass.
    passed: bool | None
    detail: str = ""
    cycles: int | None = None
    elf: str | None = None
    sha256: str | None = None
    # Time spent compiling, linking and simulating it, not waiting for CPU slots (merlin.common.cpu_pool).
    seconds: float = 0.0
    # What the engine measured beyond the cycle count (see merlin.oot.engines).
    profile: dict = field(default_factory=dict)
    # The program's ELF, objects and harness were deleted after the verdict (see prune).
    pruned: bool = False
    # The outcome is an earlier run's: same compiler tree, program, engine build and harness (see _identity).
    reused: bool = False
    # What the program's multiplications take on one matrix unit that never waits (see Design.peak_multiplications).
    peak_cycles: int | None = None


@dataclass
class Job:
    """One linked ELF to execute. ``outcome`` (a ``merlin.oot.engines.Outcome``) is filled in place."""

    elf: Path
    dest: Path
    target: str
    outcome: Any
    isa: str | None = None
    # The run accepts a build that differs from its pin (an engine that learns its build while running checks this).
    unpinned: bool = False


class Engine:
    """A driver bound to one declared option. Subclasses set ``driver`` and register themselves."""

    driver: ClassVar[str]
    batch_default: ClassVar[int] = 1

    def __init__(self, option: Option):
        self.option = option

    def without_extension(self) -> Engine:
        """This engine with the host alone, where an accelerator instruction traps, if it can run so."""
        return self

    @property
    def name(self) -> str:
        return self.option.name

    @property
    def fidelity(self) -> str:
        return self.option.fidelity

    @property
    def batch(self) -> int:
        return int(self.option.run.get("batch", self.batch_default))

    @property
    def limits(self) -> tuple[int | None, int]:
        """(``run.concurrency``, ``run.cpus``): runs of this engine at once host-wide (None: no cap), CPUs each holds."""
        return run_limits(self.option.run, self.option.where)

    @contextmanager
    def hold(self, *, priority: int | None = None, label: str = "") -> Iterator[None]:
        """The host's allowance for one run: a place under the engine's concurrency cap, then its CPU slot.

        The cap is named by target and engine (:func:`merlin.common.cpu_pool.limit`), so every Merlin
        process on the host shares it; it is taken first, so no CPU is held while waiting for it.
        """
        concurrency, cpus = self.limits
        cap = (cpu_pool.limit(f"{self.option.target}-{self.name}", concurrency, priority=priority, label=label)
               if concurrency else nullcontext())  # fmt: skip
        with cap, cpu_pool.slot(cpus, priority=priority, label=label):
            yield

    def check_available(self, tools: Tools | None) -> None:
        """Validate local dependencies before the experiment has linked a program."""
        self.command(tools, Path("forward.elf"))

    def command(self, tools: Tools | None, elf: Path, *, isa: str | None = None) -> list[str]:
        """The command that runs ``elf``; raises ToolsMissing when this host lacks the engine."""
        raise NotImplementedError

    def args(self, elf: Path) -> list[str]:
        """The declaration's ``run.args`` with ``{elf}`` filled in (default: the ELF alone)."""
        return [str(a).format(elf=elf) for a in self.option.run.get("args", ["{elf}"])]

    def env(self, job: Job) -> dict[str, str]:
        """The process environment: this one plus the declaration's ``run.env`` (``{dest}`` is the job's directory).

        Numeric-library thread counts default to the CPU slot the run holds (:func:`cpu_pool.child_env`).
        """
        extra = self.option.run.get("env") or {}
        return cpu_pool.child_env(os.environ | {str(k): str(v).format(dest=job.dest) for k, v in extra.items()})

    def execute(self, tools: Tools | None, jobs: list[Job], timeout_s: float) -> None:
        for job in jobs:
            self.run_one(tools, job, timeout_s)

    def run_one(self, tools: Tools | None, job: Job, timeout_s: float) -> None:
        outcome = job.outcome
        outcome.profile.pop("timeout_s", None)
        try:
            command = self.command(tools, job.elf, isa=job.isa)
            proc = phase_usage.run("simulate", command, cwd=job.dest, text=True,
                                  encoding="utf-8", errors="backslashreplace", timeout=timeout_s,
                                  stdin=subprocess.DEVNULL, env=self.env(job))  # fmt: skip
        except subprocess.TimeoutExpired as exc:
            # TimeoutExpired exposes captured bytes even with text=True.
            streams = (exc.stdout, exc.stderr)
            log = "".join(part.decode(errors="backslashreplace") if isinstance(part, bytes) else part or ""
                          for part in streams)
            (job.dest / f"{self.name}.log").write_text(log)
            outcome.passed, outcome.cycles = None, None
            outcome.detail = str(NotMeasured(self.name, timeout_s))
            outcome.profile["timeout_s"] = timeout_s
            return
        log = proc.stdout + proc.stderr
        (job.dest / f"{self.name}.log").write_text(log)
        outcome.passed, outcome.cycles, outcome.detail = read_result(
            log, proc.returncode, self.name, failure_markers=self.option.run.get("failure_markers", ()))
        outcome.profile.update(self.profile(job, log))

    def profile(self, job: Job, log: str) -> dict[str, Any]:
        """Measurements beyond the harness's cycle count, from the engine's output.

        By default: the text of the report file the declaration's ``run.report`` names in the job's
        directory (a timing model's summary), capped at :data:`REPORT_CHARS`, and the busy cycles that
        ``run.busy`` reads out of it (unit name to a pattern whose first group is the count).
        """
        name = self.option.run.get("report")
        path = job.dest / str(name) if name else None
        if path is None or not path.is_file():
            return {}
        text = path.read_text(errors="replace")
        busy = {unit: int(found[1]) for unit, pattern in (self.option.run.get("busy") or {}).items()
                if (found := re.search(pattern, text))}
        return {"report": text[:REPORT_CHARS], "report_path": str(path), **({"busy_cycles": busy} if busy else {})}

    # ---- pinning (merlin.oot.engines.declarations) ----

    def binaries(self, tools: Tools | None) -> dict[str, Path]:
        """The files this engine runs, keyed by the roles its declaration names; raises ToolsMissing.

        A role marked ``optional`` that is absent on this host is left out.
        """
        found = {}
        for role in self.option.binaries:
            path = self.option.locate(role)
            if path is not None:
                found[role] = path
        return found

    def check_remote(self, remote: dict[str, Any]) -> list[str]:
        """Why the remote platform differs from the declaration's ``remote`` identifiers; empty when it matches.

        For an engine with no local binary (FireSim): it asks the platform what it would run.
        """
        return [f"{self.name} cannot compare its remote pin with the platform"]

    def observed_build(self, tools: Tools | None) -> dict[str, Any]:
        """Build settings read from this host's installation, merged into the declaration by ``--repin``."""
        return {}


def run_limits(run: dict[str, Any], where: str = "run") -> tuple[int | None, int]:
    """``run.concurrency`` (a positive int, or absent: no cap) and ``run.cpus`` (a positive int, default 1); raises ValueError."""
    found = []
    for key, default in (("concurrency", None), ("cpus", 1)):
        value = run.get(key, default)
        if value is not default and (type(value) is not int or value < 1):
            raise ValueError(f"{where}: run.{key} must be a positive integer, not {value!r}")
        found.append(value)
    return found[0], found[1]


WRONG = "output elements wrong"  # After their number, at the start of the detail of a program that computed other values.


def read_result(log: str, returncode: int, engine: str = "engine", *, failure_markers=()) -> tuple[bool, int | None, str]:
    """(passed, cycles, detail) from the harness's output and the engine's exit status."""
    result = None
    first = None
    damage = []
    for line in log.splitlines():
        for failure in failure_markers:
            if failure in line:
                return False, None, f"{engine} reported {failure}"
        _, marker, record = line.partition(f"{MARKER} ")
        if not marker:
            continue
        if first is None and record.startswith("first mismatch: "):
            first = record.removeprefix("first mismatch: ").strip()
        elif record.startswith("damage: "):
            damage.append(record.removeprefix("damage: ").strip())
        elif result is None and record.startswith("cycles="):
            cycles, separator, mismatches = record.removeprefix("cycles=").partition(" mismatches=")
            words = mismatches.split(maxsplit=1)
            if separator and cycles.isdecimal() and words and words[0].isdecimal():
                result = int(cycles), int(words[0])
    if result is None and returncode == STACK_OVERRUN_EXIT:
        return False, None, "the program overran its 128 KiB stack; put large buffers in static storage"
    if result is None:
        tail = " | ".join(line.strip() for line in log.strip().splitlines()[-3:])
        return False, None, f"{engine} exit {returncode} with no result (a trap, hang or crash): {tail}"
    cycles, bad = result
    if bad:
        what = "failed output checks" if first and first.startswith("float tensor ") else WRONG
        wrong = [f"{bad - len(damage)} {what}; first: {first or '?'}"] if bad > len(damage) else []
        return False, cycles, "; ".join([*wrong, *(f"the program {what}" for what in damage)])
    if returncode != 0:
        return False, cycles, f"{engine} exit {returncode} after a correct result"
    return True, cycles, f"{cycles} cycles"


_DRIVERS: dict[str, type[Engine]] = {}


def register(cls: type[Engine]) -> type[Engine]:
    """Class decorator: make a driver available to declarations by its ``driver`` name."""
    _DRIVERS[cls.driver] = cls
    return cls


def driver_names() -> tuple[str, ...]:
    return tuple(_DRIVERS)


def build(option: Option, **kwargs: Any) -> Engine:
    """The engine for a declared option; raises ToolsMissing when it names no known driver."""
    if option.driver is None:
        raise ToolsMissing(f"{option.name}: no driver yet (declared in {option.where}; Merlin cannot run it)")
    if option.unavailable:
        raise ToolsMissing(f"{option.name}: not available yet ({option.where}): {option.unavailable}")
    if option.driver not in _DRIVERS:
        raise ToolsMissing(f"{option.name} ({option.file}): driver {option.driver!r} is not one of {driver_names()}")
    return _DRIVERS[option.driver](option, **kwargs)
