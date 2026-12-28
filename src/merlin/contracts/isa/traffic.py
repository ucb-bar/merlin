"""Collect effects per instruction and project the independent command-binding views."""

from __future__ import annotations

from typing import Literal

from ..views import Record
from .effects import action, bind_controls
from .traversal import Launches

Role = Literal["load", "store", "move", "compute", "config", "sync", "control"]


class Traffic:
    """Declare each command once. A missing effect remains unknown, an empty effect is explicit."""

    def __init__(self, instructions: list[Record], aliases: dict[str, str]) -> None:
        self._instructions = instructions
        self._catalog = {row["id"]: row for row in instructions}
        if len(self._catalog) != len(instructions):
            raise ValueError("duplicate instruction")
        self._aliases = aliases
        self._seen: set[str] = set()
        self._roles: dict[str, list[str]] = {}
        self._effects: Record = {}
        self._reads: Record = {}
        self._writes: Record = {}
        self._actions: Record = {}

    def add(
        self,
        role: Role,
        name: str,
        *,
        local: Record | None = None,
        reads: Record | None = None,
        writes: Record | None = None,
        operation: Record | None = None,
    ) -> None:
        mnemonic = self._aliases.get(name, name)
        if mnemonic not in self._catalog or mnemonic in self._seen:
            raise ValueError(f"unknown or repeated command {name}")
        if role not in ("load", "store", "move", "compute", "config", "sync", "control"):
            raise ValueError(f"unknown command role {role}")
        self._seen.add(mnemonic)
        self._roles.setdefault(role, []).append(name)
        for table, entry in (
            (self._effects, local),
            (self._reads, reads),
            (self._writes, writes),
            (self._actions, operation),
        ):
            if entry is not None:
                table[name] = entry

    def group(self, role: Role, *names: str) -> None:
        for name in names:
            self.add(role, name)

    def launch(
        self,
        launches: Launches,
        *,
        settings: tuple[str, ...] = (),
        operand_only: tuple[str, ...] = (),
        **operations: Record,
    ) -> None:
        """Bring in every launch and setup command, checking the selected ISA."""
        controls = bind_controls(self._instructions, launches.expansions)
        if (set(operations) | set(operand_only)) - launches.loops.keys() or set(settings) - set(controls):
            raise ValueError("unknown sequencer or setup command")
        for name in launches.loops:
            op = operations.get(name)
            self.add(
                "compute", name, operation=op, local={"scope": "operand_only"} if name in operand_only else None
            )
        for command in controls:
            if command in settings:
                self.add("config", command, local={}, operation=action("configuration"))
            else:
                self.add("config", command)

    @property
    def operations(self) -> Record:
        return dict(self._actions)

    def views(self, launches: Launches) -> Record:
        if not launches.loops.keys() <= set(self._roles.get("compute", ())):
            raise ValueError("missing compute role for a sequencer")
        return {
            "roles": self._roles,
            "effects": self._effects,
            "hardware_loops": launches.expansions,
            "reads": launches.reads(**self._reads),
            "writes": launches.writes(**self._writes),
        }
