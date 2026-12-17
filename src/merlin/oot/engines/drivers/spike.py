"""Spike: the ISA's functional model, with a target's functional extension.

Roles: ``spike`` (the simulator) and an optional ``extension`` (the target's ``lib<name>.so``).
``run.extension`` names the extension it registers, for ``--extension=<name>``; Spike loads that
file with ``--extlib=<path>``, so it need not be installed beside Spike. Both are passed only
when the extension file is on this host. ``run.env`` sets the extension's environment (a timing
model's switches, for example) and ``run.report`` names a report it writes (see :class:`Engine`).
An optional pinned ``gemmini-params`` role selects a libgemmini hardware profile.
``run.memory`` specifies the target's addressable memory regions.
"""

from __future__ import annotations

from pathlib import Path

from merlin.oot.engines.base import Engine, register


@register
class Spike(Engine):
    driver = "spike"

    def command(self, tools, elf: Path, *, isa: str | None = None) -> list[str]:
        found = self.binaries(tools)
        run = self.option.run
        name = run.get("extension")
        extension = [f"--extlib={found['extension']}", f"--extension={name}"] if name and "extension" in found else []
        memory = [run["memory"]] if run.get("memory") else []
        return [str(found["spike"]), *([f"--isa={isa}"] if isa else []), *extension, *memory, *self.args(elf)]

    def env(self, job):
        environment = super().env(job)
        if "gemmini-params" in self.option.binaries:
            # libgemmini reads additional timing overrides from the process environment.
            declared = self.option.run.get("env", {})
            environment = {k: v for k, v in environment.items() if not k.startswith("GEMMINI_") or k in declared}
            environment["GEMMINI_PARAMS"] = str(self.option.locate("gemmini-params").resolve())
        return environment
