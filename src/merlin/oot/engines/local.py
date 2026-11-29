"""Engines that run on this host from the chipyard checkout: Spike and the Verilator simulation."""

from __future__ import annotations

from pathlib import Path

from merlin.oot.engines import Engine, ToolsMissing, register


class Spike(Engine):
    name = "spike"
    fidelity = "functional"

    def command(self, tools, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        spike = tools.bin / "spike"
        if not spike.is_file():
            raise ToolsMissing(f"no spike in {tools.bin}")
        extension = [f"--extension={target}"] if (tools.bin.parent / "lib" / f"lib{target}.so").is_file() else []
        return [str(spike), *([f"--isa={isa}"] if isa else []), *extension, str(elf)]


class Verilator(Engine):
    name = "verilator"
    fidelity = "rtl"

    def command(self, tools, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        sim = tools.simulator(target)
        ini = tools.chipyard / "generators" / "testchipip" / "src" / "main" / "resources" / "dramsim2_ini"
        return [str(sim), "+permissive", "+dramsim", f"+dramsim_ini_dir={ini}", "+max-cycles=200000000",
                f"+loadmem={elf}", "+permissive-off", str(elf)]  # fmt: skip


register(Spike())
register(Verilator())
