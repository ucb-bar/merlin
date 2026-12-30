"""Which class of the shared CPU allowance (:mod:`merlin.common.cpu_pool`) work started by an agent run belongs to.

A run starts CPU-bound work in other processes: grader tiers (``merlin oot run`` on a round's
snapshot) and the Merlin broker (the author's ``oot_run``, its helpers' too). Each learns its
class from ``$MERLIN_CPU_PRIORITY`` (:data:`ENV`), a class name (``AGENT``, ``GRADE``,
``PREPARE``, ``CHECK``) or its number; :func:`env` sets it, :func:`priority` reads it. A background
grade also gets ``$MERLIN_CPU_PRIORITY_FILE``, a file the run rewrites to lower the grade's class when
a newer snapshot arrives (:mod:`merlin.agent.nodes.steps.background`).
Grader tiers get ``GRADE``; the broker gets ``CHECK``, so the author's own checks wait behind
grading. A child process inherits the variable, so work it starts keeps its parent's class.

:func:`run_at` runs one grading call at a class: it passes ``priority=`` when the callee takes
one (the grading path then holds its own slots), and otherwise holds one :func:`cpu_pool.slot`
of ``cpus`` around the call.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import TypeVar

from merlin.common import cpu_pool

ENV = "MERLIN_CPU_PRIORITY"
CLASSES = {"AGENT": cpu_pool.AGENT, "GRADE": cpu_pool.GRADE, "PREPARE": cpu_pool.PREPARE, "CHECK": cpu_pool.CHECK}

T = TypeVar("T")


def name(priority: int) -> str:
    """The class name of ``priority`` (its number when it has none)."""
    return next((k for k, v in CLASSES.items() if v == priority), str(priority))


def priority(default: int = cpu_pool.GRADE, environ: Mapping[str, str] | None = None) -> int:
    """The class ``$MERLIN_CPU_PRIORITY`` names (a name, any case, or a number); ``default`` when unset or unknown.

    A class that ``$MERLIN_CPU_PRIORITY_FILE`` names lowers it (:func:`merlin.common.cpu_pool.priority`).
    """
    return cpu_pool.priority(default, environ)


def env(priority: int) -> dict[str, str]:
    """The variable that puts a child process's work in class ``priority``."""
    return {ENV: name(priority)}


def run_at(priority: int, func: Callable[..., T], *args, cpus: int = 1, label: str = "", **kwargs) -> T:
    """``func(*args, **kwargs)`` at class ``priority``: passed on if ``func`` takes it, else one slot held around it."""
    try:
        takes = "priority" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        takes = False
    if takes:
        return func(*args, priority=priority, **kwargs)
    with cpu_pool.slot(cpus, priority=priority, label=label):
        return func(*args, **kwargs)
