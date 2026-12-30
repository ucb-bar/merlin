"""A chipyard RTL test harness binary (the Verilator simulation, or any simulator with its plusargs).

Role: ``simulator``. The command is the binary followed by ``run.args`` with ``{elf}`` filled in,
e.g. ``["+permissive", "+max-cycles=N", "+loadmem={elf}", "+permissive-off", "{elf}"]``; the
memory model and every other plusarg that changes cycles belong in the declaration.
"""

from __future__ import annotations

from pathlib import Path

from merlin.oot.engines.base import Engine, register


@register
class Verilator(Engine):
    driver = "verilator"

    def command(self, tools, elf: Path, *, isa: str | None = None) -> list[str]:
        return [str(self.binaries(tools)["simulator"]), *self.args(elf)]
