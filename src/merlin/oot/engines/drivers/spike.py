"""Spike: the ISA's functional model, with a target's functional extension.

Roles: ``spike`` (the simulator) and an optional ``extension`` (the target's ``lib<name>.so``,
installed beside Spike). ``run.extension`` names it for ``--extension=<name>``, which Spike
passes only when the extension file is on this host.
"""

from __future__ import annotations

from pathlib import Path

from merlin.oot.engines.base import Engine, register


@register
class Spike(Engine):
    driver = "spike"

    def command(self, tools, elf: Path, *, isa: str | None = None) -> list[str]:
        found = self.binaries(tools)
        name = self.option.run.get("extension")
        extension = [f"--extension={name}"] if name and "extension" in found else []
        return [str(found["spike"]), *([f"--isa={isa}"] if isa else []), *extension, *self.args(elf)]
