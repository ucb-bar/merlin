"""Spike: the ISA's functional model, with a target's functional extension.

Roles: ``spike`` (the simulator) and an optional ``extension`` (the target's ``lib<name>.so``).
``run.extension`` names the extension it registers, for ``--extension=<name>``; Spike loads that
file with ``--extlib=<path>``, so it need not be installed beside Spike. Both are passed only
when the extension file is on this host. ``run.env`` sets the extension's environment (a timing
model's switches, for example) and ``run.report`` names a report it writes (see :class:`Engine`).
An optional pinned ``<model>-params`` role is the extension's hardware profile, passed as ``<MODEL>_PARAMS``.
``run.memory`` specifies the target's addressable memory regions and ``run.isa`` its CPU's instruction set.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from merlin.oot.engines.base import Engine, register


@register
class Spike(Engine):
    driver = "spike"

    def without_extension(self) -> Engine:
        run = {key: value for key, value in self.option.run.items() if key != "extension"}
        return type(self)(replace(self.option, run=run))

    def command(self, tools, elf: Path, *, isa: str | None = None) -> list[str]:
        found = self.binaries(tools)
        run = self.option.run
        isa = isa or run.get("isa")
        name = run.get("extension")
        extension = [f"--extlib={found['extension']}", f"--extension={name}"] if name and "extension" in found else []
        memory = [run["memory"]] if run.get("memory") else []
        return [str(found["spike"]), *([f"--isa={isa}"] if isa else []), *extension, *memory, *self.args(elf)]

    @property
    def hardware_profiles(self) -> list[str]:
        """The declared roles that hold a hardware profile for the extension."""
        return [role for role in self.option.binaries if role.endswith("-params")]

    def env(self, job):
        environment = super().env(job)
        for role in self.hardware_profiles:
            # The extension also reads timing overrides from <MODEL>_*: keep only the declared ones.
            prefix = role.removesuffix("params").replace("-", "_").upper()
            declared = self.option.run.get("env", {})
            environment = {k: v for k, v in environment.items() if not k.startswith(prefix) or k in declared}
            environment[prefix + "PARAMS"] = str(self.option.locate(role).resolve())
        return environment
