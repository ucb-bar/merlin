"""Engines that run on this host from the chipyard checkout: Spike and the Verilator simulation."""

from __future__ import annotations

from pathlib import Path

from merlin.oot.engines import Engine, ToolsMissing, register

#: The simulated DRAM of the exact RTL engines: SimDRAM's ``mm_magic`` (fixed latency), which is the
#: only memory model the gsim harness has. Verilator runs without ``+dramsim`` so both engines report
#: the same cycles for the same ELF and either can grade.
MEMORY_MODEL = "mm_magic"


class Spike(Engine):
    name = "spike"
    fidelity = "functional"

    def command(self, tools, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        spike = self.binaries(tools, target)["*"]
        if not spike.is_file():
            raise ToolsMissing(f"no spike in {tools.bin}")
        extension = [f"--extension={target}"] if self._extension(tools, target).is_file() else []
        return [str(spike), *([f"--isa={isa}"] if isa else []), *extension, str(elf)]

    def binaries(self, tools, target: str) -> dict[str, Path]:
        if tools is None:
            raise ToolsMissing("no RISC-V toolchain: set MERLIN_EXT_CHIPYARD")
        found = {"*": tools.bin / "spike"}
        if self._extension(tools, target).is_file():
            found[target] = self._extension(tools, target)
        return found

    @staticmethod
    def _extension(tools, target: str) -> Path:
        return tools.bin.parent / "lib" / f"lib{target}.so"


class Verilator(Engine):
    name = "verilator"
    fidelity = "rtl"

    def command(self, tools, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        sim = self.binaries(tools, target)[target]
        return [str(sim), "+permissive", "+max-cycles=200000000", f"+loadmem={elf}", "+permissive-off",
                str(elf)]  # fmt: skip

    def binaries(self, tools, target: str) -> dict[str, Path]:
        if tools is None:
            raise ToolsMissing("no chipyard checkout: set MERLIN_EXT_CHIPYARD")
        return {target: tools.simulator(target)}


register(Spike())
register(Verilator())
