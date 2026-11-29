"""Loops: one module per loop, each an ordered list of steps and the roles they staff.

A loop module defines ``LOOP = Loop(...)``. The architect runs its steps in order
every round until a step returns a stop reason, and opens one Codex session per
role the loop names. Adding a loop means adding a module here; steps come from
:mod:`merlin.agent.nodes.steps` and roles from :mod:`merlin.agent.subagents`.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass

from merlin.agent.nodes.steps.base import Step
from merlin.agent.subagents import ROLES


@dataclass(frozen=True)
class Loop:
    name: str
    summary: str
    steps: tuple[Step, ...]

    @property
    def roles(self) -> tuple[str, ...]:
        """Roles the steps use, in first-use order."""
        return tuple(dict.fromkeys(s.role for s in self.steps if hasattr(s, "role")))

    def validate(self) -> None:
        names = [s.name for s in self.steps]
        if "record" not in names:
            raise ValueError(f"loop {self.name}: needs a Record step, or rounds never advance")
        unknown = [r for r in self.roles if r not in ROLES]
        if unknown:
            raise ValueError(f"loop {self.name}: unknown roles {unknown}; defined: {', '.join(ROLES)}")
        for before, after in (("turn", "record"), ("grade", "record"), ("audit", "record"), ("record", "decide")):
            if after in names and (before not in names or names.index(before) > names.index(after)):
                raise ValueError(f"loop {self.name}: step {after!r} needs {before!r} before it")


def _discover() -> dict[str, Loop]:
    loops: dict[str, Loop] = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        loop = importlib.import_module(f"{__name__}.{info.name}").LOOP
        loop.validate()
        if loop.name in loops:
            raise ValueError(f"loop {loop.name!r} is defined twice")
        loops[loop.name] = loop
    return loops


LOOPS: dict[str, Loop] = _discover()


def get(name: str) -> Loop:
    try:
        return LOOPS[name]
    except KeyError:
        raise ValueError(f"unknown loop {name!r}; defined: {', '.join(LOOPS)}") from None


__all__ = ["LOOPS", "Loop", "get"]
