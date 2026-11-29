"""Spike: the ISA's functional model, with a target's functional extension.

Roles: ``spike`` (the simulator) and an optional ``extension`` (the target's ``lib<name>.so``).
``run.extension`` names the extension it registers, for ``--extension=<name>``; Spike loads that
file with ``--extlib=<path>``, so it need not be installed beside Spike. Both are passed only
when the extension file is on this host. ``run.env`` sets the extension's environment (a timing
model's switches, for example) and ``run.report`` names a report it writes (see :class:`Engine`).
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
        extension = [f"--extlib={found['extension']}", f"--extension={name}"] if name and "extension" in found else []
        return [str(found["spike"]), *([f"--isa={isa}"] if isa else []), *extension, *self.args(elf)]
