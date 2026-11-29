"""One CPU allowance shared by everything Merlin runs at once: builds, simulators, grading, agents.

This is the interface; its first body is in-process only. A work item holds :func:`slot` while it
runs a CPU-bound tool::

    with cpu_pool.slot(priority=cpu_pool.GRADE, label="verilator gemm_0"):
        subprocess.run(...)

Lower priority numbers are served first (``AGENT`` before ``GRADE`` before ``PREPARE`` before
``CHECK``). :func:`capacity` is ``$MERLIN_CPUS``, else the CPUs this process may use.
:func:`child_env` is the environment a tool should get so numeric libraries do not start a thread
per CPU inside a slot. :func:`status` reports what is held and queued.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

AGENT, GRADE, PREPARE, CHECK = 0, 1, 2, 3

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def capacity() -> int:
    raw = os.environ.get("MERLIN_CPUS", "").strip()
    if raw:
        return max(1, int(raw))
    return max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


_lock = threading.Condition()
_held: dict[int, tuple[int, str]] = {}
_queue: list[tuple[int, int, int]] = []  # (priority, ticket, cpus)
_tickets = iter(range(1 << 62))


@contextmanager
def slot(cpus: int = 1, *, priority: int = GRADE, label: str = "") -> Iterator[None]:
    """Hold ``cpus`` CPUs of the allowance while the block runs; wait, by priority, until they are free."""
    cpus = max(1, min(cpus, capacity()))
    with _lock:
        ticket = next(_tickets)
        entry = (priority, ticket, cpus)
        _queue.append(entry)
        _queue.sort()
        while _queue[0] != entry or sum(n for n, _ in _held.values()) + cpus > capacity():
            _lock.wait()
        _queue.pop(0)
        _held[ticket] = (cpus, label)
        _lock.notify_all()
    try:
        yield
    finally:
        with _lock:
            del _held[ticket]
            _lock.notify_all()


def child_env(env: Mapping[str, str] | None = None, threads: int = 1) -> dict[str, str]:
    """``env`` (default the process's) with numeric-library thread counts set to ``threads`` unless already set."""
    out = dict(os.environ if env is None else env)
    for name in _THREAD_VARS:
        out.setdefault(name, str(threads))
    return out


def status() -> dict:
    with _lock:
        return {"capacity": capacity(), "held": sorted(label for _, label in _held.values()),
                "held_cpus": sum(n for n, _ in _held.values()), "queued": len(_queue)}  # fmt: skip
