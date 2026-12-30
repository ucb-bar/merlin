"""Engines that execute a linked harness ELF: ``merlin oot run --fidelity LEVEL`` (or ``--engine NAME``).

Every engine has a *fidelity*, which says what its cycle counts mean:

``functional``      the ISA's semantics only; cycles are not a timing measurement (Spike)
``cycle-approx``    a timing model applied to the executed instructions (Annotated Spike)
``cycle-accurate``  the elaborated RTL, cycle by cycle (Verilator, gsim)
``fpga-sim``        the RTL on an FPGA, with that platform's memory system (FireSim); final tiers only

Cycle counts compare only within one fidelity and one engine build; graders report both
with every measurement.

The simulators themselves are target-specific, so a design declares them as data:
``<design>/sims/<fidelity>.json`` lists every option for a level in preference order, with
its sources, binaries and pins (:mod:`.declarations`). The code here is generic: each kind
of simulator has a *driver* (:mod:`.drivers`), and an engine is a driver bound to one
declared option. An engine executes jobs in batches of ``batch``; a local engine runs one
process per job, a remote one may pack several ELFs into one submission. For each job it
fills the job's outcome from the harness's output (:func:`read_result`) and may add
``profile`` measurements beyond the cycle count (busy cycles per unit, instruction classes).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from merlin.oot.engines.base import (
           FIDELITIES,
           MARKER,
           STACK_OVERRUN_EXIT,
           Engine,
           Job,
           NotMeasured,
           Outcome,
           ToolsMissing,
           build,
           driver_names,
           read_result,
           register,
           watchdog,
)
from merlin.oot.engines.declarations import Choice, PinMismatch, choose, engine

# isort: off
from merlin.oot.engines import drivers as _drivers  # noqa: E402,F401  (registers every driver)
# isort: on

if TYPE_CHECKING:
    from merlin.runtime.toolchain import Tools

DEFAULT_FIDELITY = "functional"


def select(target: str, *, fidelity: str | None = None, engine: str | None = None, tools: Tools | None = None,
           unpinned: bool = False, sims: Path | None = None, design: Path | None = None) -> Choice:  # fmt: skip
    """The engine a run of ``target`` uses: ``engine`` by name, else the first usable option of ``fidelity``."""
    if engine is None and fidelity is None:
        fidelity = DEFAULT_FIDELITY
    return choose(target, fidelity=fidelity, engine=engine, tools=tools, unpinned=unpinned, sims=sims, design=design)


__all__ = ["DEFAULT_FIDELITY", "FIDELITIES", "MARKER", "Choice", "Engine", "Job", "NotMeasured", "Outcome", "PinMismatch", "STACK_OVERRUN_EXIT", "ToolsMissing", "build", "choose",
           "driver_names", "engine", "read_result", "register", "select", "watchdog"]  # fmt: skip
