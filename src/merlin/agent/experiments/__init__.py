"""Experiment levels: what the agent is given, as a nested ladder of tool grants.

Each ``levelN.py`` defines one :class:`Level`: the tools it adds over its parent.
A level describes what the author *receives*, never a result. An experiment is a
level plus an ablation, written ``EL3+web_search-schedule``: ``--with`` adds tools the
level lacks, ``--without`` removes tools it has. A feedback treatment the run
turns on (``experiment.feedback``) is appended as ``~name``, as in
``EL3~unused-tools``, because it changes what the author is told. For the same reason a
feedback level other than the default (``experiment.feedback_level``, see
:data:`merlin.agent.config.FEEDBACK_LEVELS`) is appended as ``@level``, as in
``EL3@performance``. :func:`resolve` turns that into
a :class:`Grant`, which the architect records with the run. Compare recorded tools, inputs and budgets across versions.

Adding a level means adding ``levelN.py``; tools are referred to by name only
(see :mod:`merlin.agent.nodes.tools`).
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from merlin.agent.config import DEFAULT_FEEDBACK_LEVEL
from merlin.agent.nodes.tools import TOOLS, ToolSpec


@dataclass(frozen=True)
class Level:
    number: int
    name: str
    adds: tuple[str, ...]
    parent: int | None = None
    # How this level relates to the historical EL ladder, when it differs.
    note: str = ""

    @property
    def id(self) -> str:
        return f"EL{self.number}"


def _discover() -> dict[int, Level]:
    levels: dict[int, Level] = {}
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("level"):
            level = importlib.import_module(f"{__name__}.{info.name}").LEVEL
            if level.number in levels:
                raise ValueError(f"level {level.number} is defined twice")
            levels[level.number] = level
    return dict(sorted(levels.items()))


LEVELS: dict[int, Level] = _discover()


def level_tools(number: int) -> tuple[str, ...]:
    """Every tool a level grants: its own and its ancestors', in ladder order."""
    level = _level(number)
    inherited = level_tools(level.parent) if level.parent is not None else ()
    return inherited + tuple(t for t in level.adds if t not in inherited)


@dataclass(frozen=True)
class Grant:
    level: Level
    tools: tuple[ToolSpec, ...]
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    feedback: tuple[str, ...] = ()
    feedback_level: str = DEFAULT_FEEDBACK_LEVEL

    @property
    def id(self) -> str:
        return (
            self.level.id
            + "".join(f"+{n}" for n in self.added)
            + "".join(f"-{n}" for n in self.removed)
            + ("" if self.feedback_level == DEFAULT_FEEDBACK_LEVEL else f"@{self.feedback_level}")
            + "".join(f"~{n}" for n in self.feedback)
        )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tools)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "level": self.level.id,
            "level_name": self.level.name,
            "tools": [
                {"name": t.name, "transport": t.transport.value, "enforced_by": t.transport.enforced_by}
                for t in self.tools
            ],
            "added": list(self.added),
            "removed": list(self.removed),
            "feedback": list(self.feedback),
            "feedback_level": self.feedback_level,
        }


def resolve(
    level: int,
    *,
    add: Iterable[str] = (),
    drop: Iterable[str] = (),
    extra: Iterable[ToolSpec] = (),
    feedback: Iterable[str] = (),
    feedback_level: str = DEFAULT_FEEDBACK_LEVEL,
) -> Grant:
    """The tools for ``level`` with ``add`` and ``drop`` applied, the feedback treatments on, and the feedback level.

    ``extra`` are task-provided tools (skills) granted at every level; they can be
    dropped by name like any other. Contradictions are errors, not no-ops: adding
    a tool the level already grants, or dropping one it does not, would make the
    grant id lie about what changed.
    """
    available = dict(TOOLS)
    extra = list(extra)
    for tool in extra:
        if tool.name in available and available[tool.name] is not tool:
            raise ValueError(f"task tool {tool.name!r} has the same name as a Merlin tool")
        available[tool.name] = tool
    base = list(dict.fromkeys([*level_tools(level), *(t.name for t in extra)]))
    add, drop = tuple(dict.fromkeys(add)), tuple(dict.fromkeys(drop))
    for name in (*add, *drop):
        if name not in available:
            raise ValueError(f"unknown tool {name!r}; known: {', '.join(sorted(available))}")
    for name in add:
        if name in base:
            raise ValueError(f"{_level(level).id} already grants {name!r}")
    for name in drop:
        if name not in base:
            raise ValueError(f"{_level(level).id} does not grant {name!r}")
    names = [n for n in base if n not in drop] + list(add)
    tools = tuple(available[n] for n in names)
    return Grant(_level(level), tools, add, drop, tuple(dict.fromkeys(feedback)), feedback_level)


def _level(number: int) -> Level:
    try:
        return LEVELS[number]
    except KeyError:
        raise ValueError(f"unknown level {number}; defined: {', '.join(map(str, LEVELS))}") from None


__all__ = ["LEVELS", "Grant", "Level", "level_tools", "resolve"]
