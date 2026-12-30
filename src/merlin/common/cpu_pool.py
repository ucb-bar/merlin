"""One CPU allowance per host, shared by everything Merlin runs at once: builds, simulators, grading, agents.

A work item holds :func:`slot` while it runs a CPU-bound tool::

    with cpu_pool.slot(priority=cpu_pool.GRADE, label="verilator gemm_0"):
        subprocess.run(..., env=cpu_pool.child_env())

The allowance is :func:`capacity` CPUs: ``$MERLIN_CPUS``, else the CPUs this process may run on
(its affinity). Every Merlin process on the host shares it through a pool directory,
``$MERLIN_CPU_POOL``, else ``<cache root>/cpu-pool`` (:func:`merlin.common.cache.root`), so parallel
study arms, a background job runner and a ``merlin oot run`` an agent started all draw on one
allowance. ``MERLIN_CPU_POOL=off`` turns the pool off: :func:`slot` and :func:`limit` then wait for
nothing.

How it works. ``cpus/slot-<n>`` is one file per CPU; holding a slot is holding an exclusive
``flock`` on that many of them, so a holder that dies (killed, crashed) releases its slots with its
last file descriptor: nothing leaks. A request that cannot be served at once queues as a file in
``cpus/waiters/`` named by its priority and arrival time, flock'd by its owner (a dead owner's entry
is recognised by its free lock and removed). A waiter takes free slots only when enough are free
for every live waiter ahead of it as well, so lower priority numbers are served first host-wide:
``AGENT`` (work an agent waits on) before ``GRADE`` before ``PREPARE`` before ``CHECK``
(self-checks); within a priority, interleave candidates and then their tier processes. A request that names no priority gets
:func:`priority`: ``$MERLIN_CPU_PRIORITY`` (a class name in any case, or a number), else ``GRADE``,
lowered to the class ``$MERLIN_CPU_PRIORITY_FILE`` names when that file names a lower one. The file is
read at every request, so whoever owns it can demote (or restore) a running process's future
requests: an agent run lowers an older snapshot's background grade when a newer one arrives. Waiters
poll (in-process releases wake them at once). Only the first waiter of a process reads the queue, because no
other one there can be served before it.

Nested requests reuse the held slot. A thread that holds a slot and asks for another one runs the
inner block inside the outer slot without waiting (waiting there could deadlock: every slot held by
an outer block waiting for an inner one). The same holds across processes: :func:`child_env`, called
while holding a slot, marks the child's environment (``$MERLIN_CPU_HELD``), and every slot request in
that child reuses its parent's. :func:`carry` hands the held slot to worker threads.

:func:`limit` is a named host-wide concurrency cap in the same directory (``limits/<name>/``), e.g.
"at most four Verilator runs at once" from a simulator's declaration. Take a limit before a CPU slot,
never while holding one for the same work, so a limit holder never waits on a CPU held by someone
waiting on that limit. :func:`status` (``merlin cache cpus``, ``python -m merlin.common.cpu_pool``)
reports what is held and queued host-wide.
"""

from __future__ import annotations

import contextvars
import fcntl
import hashlib
import itertools
import json
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from merlin.common.text import portable_name

AGENT, GRADE, PREPARE, CHECK = 0, 1, 2, 3
NAMES = {"agent": AGENT, "grade": GRADE, "prepare": PREPARE, "check": CHECK}
CPUS_ENV, POOL_ENV, PRIORITY_ENV, HELD_ENV = "MERLIN_CPUS", "MERLIN_CPU_POOL", "MERLIN_CPU_PRIORITY", "MERLIN_CPU_HELD"
CANDIDATE_ENV = "MERLIN_CPU_CANDIDATE"
INTEGRATION_ENV = "MERLIN_CPU_INTEGRATION"
PRIORITY_FILE_ENV = "MERLIN_CPU_PRIORITY_FILE"
BACKGROUND_RESERVE_ENV = "MERLIN_CPU_BACKGROUND_RESERVE"
#: How often a waiter re-checks for slots other processes freed: at the front of the queue, and deeper in it.
POLL_S, DEEP_POLL_S = 0.05, 0.25

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def capacity() -> int:
    """``$MERLIN_CPUS``, else the CPUs this process may run on."""
    raw = os.environ.get(CPUS_ENV, "").strip()
    if raw:
        return max(1, int(raw))
    return max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


def priority(default: int = GRADE, environ: Mapping[str, str] | None = None) -> int:
    """The class ``$MERLIN_CPU_PRIORITY`` names (a class name in any case, or a number); ``default`` when unset or unknown.

    When ``$MERLIN_CPU_PRIORITY_FILE`` names a file holding a lower class (a larger number), that class
    is returned instead: the file can lower a request, never raise it. It is read on every call.
    :func:`merlin.agent.nodes.cpu.priority` reads the same way; the agent sets the variable for the
    processes a run starts (grader tiers ``GRADE``, the broker and its helpers ``CHECK``) and the file
    for background grades (:mod:`merlin.agent.nodes.steps.background`).
    """
    environ = os.environ if environ is None else environ
    level = _level(environ.get(PRIORITY_ENV, ""), default)
    path = environ.get(PRIORITY_FILE_ENV, "").strip()
    if path:
        try:
            level = max(level, _level(Path(path).read_text(), level))
        except OSError:  # no file (yet, or any more): the variable alone decides
            pass
    return level


def _level(raw: str, default: int) -> int:
    raw = raw.strip()
    if raw.lower() in NAMES:
        return NAMES[raw.lower()]
    try:
        return max(0, int(raw))
    except ValueError:
        return default


_priority = priority  # slot() and limit() take a ``priority`` argument that hides the function


def directory() -> Path | None:
    """The pool directory: ``$MERLIN_CPU_POOL``, else ``<cache root>/cpu-pool``; None when it is ``off``."""
    raw = os.environ.get(POOL_ENV, "").strip()
    if raw.lower() == "off":
        return None
    if raw:
        return Path(raw).expanduser()
    from merlin.common import cache

    return cache.root() / "cpu-pool"


# ---- one gate: N flock'd slot files and a queue of waiter files ------------------------------------

_wake = threading.Condition()  # releases in this process wake its waiters before the next poll
_waiting: dict[Path, set[tuple]] = {}  # this process's queued keys by gate, guarded by _wake
_seq = itertools.count()
os.register_at_fork(after_in_child=_waiting.clear)  # a forked child has none of these waiters


def _try_lock(path: Path) -> int | None:
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except FileNotFoundError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


class _Gate:
    """``size`` interchangeable slots in ``root``; a request takes ``cpus`` of them."""

    def __init__(self, root: Path, size: int):
        self.root, self.size, self.waiters = root, size, root / "waiters"
        self.waiters.mkdir(parents=True, exist_ok=True)

    def _slots(self) -> list[Path]:
        return [self.root / f"slot-{n}" for n in range(self.size)]

    def take(self, cpus: int, note: str) -> list[int] | None:
        """``cpus`` slots' locked descriptors (each slot file says who holds it), or None."""
        fds = []
        for path in self._slots():
            fd = _try_lock(path)
            if fd is not None:
                fds.append(fd)
                if len(fds) == cpus:
                    for held in fds:
                        os.ftruncate(held, 0)
                        os.pwrite(held, note.encode(), 0)
                    return fds
        self.release(fds, wake=False)
        return None

    def release(self, fds: list[int], *, wake: bool = True) -> None:
        for fd in fds:
            os.close(fd)  # the last descriptor closed drops the flock
        if wake:
            with _wake:
                _wake.notify_all()

    def free(self) -> int:
        count = 0
        for path in self._slots():
            fd = _try_lock(path)
            if fd is not None:
                os.close(fd)
                count += 1
        return count

    def queue(self) -> list[tuple[tuple, int, str]]:
        """Live waiters as ((priority, arrival, tie), cpus, file name), front first; dead owners' entries removed."""
        found = []
        for path in self.waiters.glob("w-*"):
            parts = path.name.split("-")
            if len(parts) != 6 or not all(p.isdigit() for p in parts[1:5]):  # a staging file, or not ours
                continue
            try:
                fd = os.open(path, os.O_RDONLY)
            except FileNotFoundError:  # served, or removed by another reader, since the listing
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                path.unlink(missing_ok=True)  # its owner is gone
                continue
            except BlockingIOError:
                pass
            finally:
                os.close(fd)
            found.append((_key(path.name), int(parts[3]), path.name))
        # Recompute from active grants. At saturation just one slot may
        # reopen per poll, so restarting the split at zero can starve authors.
        if self.root.name not in {"cpus", "background-cpus"} or self.size == 1:
            return _interleave(found, balance=None)
        classes = {key[2].endswith(".integrate") for key, _, _ in found if key[0] == GRADE}
        balance = 0
        if len(classes) == 2:
            balance = sum(h["cpus"] * (3 if h.get("integration") else -2)
                          for h in self.holders() if h["priority"] == GRADE)
        return _interleave(found, balance=balance)

    def enqueue(self, name: str) -> tuple[Path, int]:
        """The waiter file ``name``, locked before it is visible so no one mistakes it for a dead owner's."""
        staging = self.waiters / f".new-{name}"
        fd = os.open(staging, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.rename(staging, self.waiters / name)
        return self.waiters / name, fd

    def acquire(self, cpus: int, level: int, note: str, timeout: float | None = None) -> list[int]:
        deadline = None if timeout is None else time.monotonic() + timeout
        mine = f"w-{level}-{time.time_ns():020d}-{cpus}-{os.getpid()}-{next(_seq):06d}{secrets.token_hex(3)}"
        if candidate := os.environ.get(CANDIDATE_ENV):
            mine += "." + hashlib.sha256(candidate.encode()).hexdigest()[:24]
        if level == GRADE and self.root.name in {"cpus", "background-cpus"} and os.environ.get(INTEGRATION_ENV) == "1":
            mine += ".integrate" if candidate else f".{os.getpid()}.integrate"
        key, entry = _key(mine), None
        try:
            while True:
                with _wake:
                    first = all(key <= other for other in _waiting.get(self.root, ()))
                queue = self.queue() if first else ()
                if not first:
                    ahead = self.size
                elif entry is None:
                    # A newcomer must join the same ordering as queued workers.
                    ahead = sum(n for k, n, _ in queue if k < key)
                else:
                    ahead = sum(n for _, n, _ in itertools.takewhile(lambda row: row[2] != mine, queue))
                if first and ahead + cpus <= self.free():
                    fds = self.take(cpus, note)
                    if fds is not None:
                        return fds
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"no {cpus} CPU slot(s) free in {self.root} within {timeout}s")
                if entry is None:  # queue, then look again: a slot may have been freed meanwhile
                    entry = self.enqueue(mine)
                    with _wake:
                        _waiting.setdefault(self.root, set()).add(key)
                    continue
                with _wake:
                    _wake.wait(POLL_S if ahead < self.size else DEEP_POLL_S)
        finally:
            if entry is not None:
                entry[0].unlink(missing_ok=True)
                os.close(entry[1])
                with _wake:
                    _waiting[self.root].discard(key)
                    _wake.notify_all()

    def holders(self) -> list[dict]:
        """One row per hold: who (pid), at what priority, for what, and how many slots."""
        rows: dict[str, dict] = {}
        for path in sorted(self.root.glob("slot-*")):
            fd = _try_lock(path)
            if fd is not None:  # free
                os.close(fd)
                continue
            try:
                raw = json.loads(path.read_text() or "{}")
            except (OSError, ValueError):  # a holder that is still writing its note
                raw = {}
            row = rows.setdefault(raw.get("hold", path.name), {"pid": raw.get("pid"), "priority": raw.get("priority"),
                                                               "label": raw.get("label") or ""})  # fmt: skip
            if raw.get("integration"):
                row["integration"] = True
            row["cpus"] = row.get("cpus", 0) + 1
        return list(rows.values())


def _interleave(waiters: list[tuple[tuple, int, str]], *, balance: int | None = 0) -> list[tuple[tuple, int, str]]:
    """Share each priority class across candidates, then across each candidate's tiers."""
    tiers, ranked = {}, []
    for row in sorted(waiters):
        (level, arrival, tie), _, _ = row
        pid, _, ticket = tie.partition("-")
        candidate = ticket.partition(".")[2] or pid
        requester = (level, candidate, pid)
        wave = tiers.get(requester, 0)
        tiers[requester] = wave + 1
        ranked.append(((level, wave, arrival, tie), candidate, row))
    waves, result = {}, []
    for (level, _, arrival, tie), candidate, row in sorted(ranked):
        owner = (level, candidate)
        wave = waves.get(owner, 0)
        waves[owner] = wave + 1
        result.append(((level, wave, arrival, tie), row))
    ordered = [row for _, row in sorted(result)]
    return ordered if balance is None else list(_share_grades(ordered, balance))


def _share_grades(ordered, balance):
    """Give independent grades two of five CPU admissions under contention.

    Preserve other priority classes and candidate order inside each group.
    No capacity stays reserved when only one group has work. Account for
    multi-CPU requests in slot units, without splitting a request.
    """
    for level, group in itertools.groupby(ordered, key=lambda row: row[0][0]):
        if level != GRADE:
            yield from group
            continue
        integration, authors = [], []
        for row in group:
            (integration if row[0][2].endswith(".integrate") else authors).append(row)
        i = j = 0
        cost = balance
        while i < len(integration) and j < len(authors):
            if cost <= 0:
                row = integration[i]
                cost += 3 * row[1]
                i += 1
            else:
                row = authors[j]
                cost -= 2 * row[1]
                j += 1
            yield row
        yield from integration[i:]
        yield from authors[j:]


def _key(name: str) -> tuple[int, int, str]:
    """A waiter file's place in the queue: (priority, arrival in ns, tie-break)."""
    parts = name.split("-")
    return int(parts[1]), int(parts[2]), f"{parts[4]}-{parts[5]}"


def _gate(*parts: str, size: int) -> _Gate | None:
    root = directory()
    return None if root is None else _Gate(root.joinpath(*parts), size)


def _note(level: int, label: str) -> str:
    note = {"hold": secrets.token_hex(6), "pid": os.getpid(), "priority": level, "label": label}
    if level == GRADE and os.environ.get(INTEGRATION_ENV) == "1":
        note["integration"] = True
    return json.dumps(note)


# ---- the interface ------------------------------------------------------------------------------

_inherited = os.environ.get(HELD_ENV, "").strip()
_HELD: contextvars.ContextVar[int] = contextvars.ContextVar(
    "merlin_cpu_held", default=int(_inherited) if _inherited.isdigit() else 0)  # fmt: skip


def held() -> int:
    """CPUs the caller already holds: its thread's slot, a slot :func:`carry` handed it, or its parent's."""
    return _HELD.get()


@contextmanager
def slot(cpus: int = 1, *, priority: int | None = None, label: str = "",
         timeout: float | None = None) -> Iterator[None]:  # fmt: skip
    """Hold ``cpus`` CPUs of the host's allowance while the block runs; wait, by priority, until they are free.

    ``priority`` defaults to :func:`priority` (``$MERLIN_CPU_PRIORITY``, else ``GRADE``). A caller that already holds a slot (:func:`held`) runs the block inside it at once. ``timeout``
    (seconds) raises TimeoutError instead of waiting longer.
    """
    gate = None if held() else _gate("cpus", size=capacity())
    if gate is None:
        yield
        return
    queued = time.monotonic()
    cpus, level = max(1, min(int(cpus), gate.size)), _priority() if priority is None else priority
    reserve = int(os.environ.get(BACKGROUND_RESERVE_ENV, "0")) if level != AGENT else 0
    # Broad grades take a shared cap first, leaving slots available to interactive checks.
    background = _gate("background-cpus", size=max(1, gate.size - reserve)) if reserve > 0 and gate.size > 1 else None
    if background is not None:
        cpus = min(cpus, background.size)
        background_fds = background.acquire(cpus, level, _note(level, label), timeout)
    try:
        fds = gate.acquire(cpus, level, _note(level, label), timeout)
        token = _HELD.set(cpus)
        acquired = time.monotonic()
        try:
            yield
        finally:
            _HELD.reset(token)
            gate.release(fds)
            if log := os.environ.get("MERLIN_PHASE_LOG"):
                event = {"phase": "slot", "wait_s": acquired - queued, "cpus": cpus,
                         "held_s": time.monotonic() - acquired, "priority": level,
                         "integration": os.environ.get(INTEGRATION_ENV) == "1"}
                try:
                    with Path(log).open("a") as stream:
                        stream.write(json.dumps(event) + "\n")
                except OSError:
                    pass
    finally:
        if background is not None:
            background.release(background_fds)


@contextmanager
def limit(name: str, concurrency: int, *, priority: int | None = None, label: str = "",
          timeout: float | None = None) -> Iterator[None]:  # fmt: skip
    """At most ``concurrency`` blocks named ``name`` at once host-wide (take it before a CPU :func:`slot`)."""
    clean = portable_name(name).strip("-") or "limit"
    gate = _gate("limits", clean, size=max(1, int(concurrency)))
    if gate is None:
        yield
        return
    level = _priority() if priority is None else priority
    fds = gate.acquire(1, level, _note(level, label), timeout)
    try:
        yield
    finally:
        gate.release(fds)


def carry(work: Callable) -> Callable:
    """``work`` bound to the caller's held slot, for a worker thread: its slot requests reuse the caller's."""
    cpus = held()
    if not cpus:
        return work

    def carried(*args, **kwargs):
        token = _HELD.set(cpus)
        try:
            return work(*args, **kwargs)
        finally:
            _HELD.reset(token)

    return carried


def child_env(env: Mapping[str, str] | None = None, threads: int | None = None) -> dict[str, str]:
    """``env`` (default the process's) for a CPU-bound child: numeric-library thread counts set unless already set.

    ``threads`` defaults to the CPUs the caller holds (one outside a slot). Inside a slot the child is
    marked as running in it (``$MERLIN_CPU_HELD``), so a Merlin child does not queue behind its parent.
    """
    out = dict(os.environ if env is None else env)
    for name in _THREAD_VARS:
        out.setdefault(name, str(threads or held() or 1))
    if held():
        out[HELD_ENV] = str(held())
    return out


def status() -> dict:
    """The host-wide pool: capacity, holders (``held`` labels, ``holders`` rows), held CPUs, queued requests, limits."""
    root, cap = directory(), capacity()
    if root is None:
        return {"capacity": cap, "pool": "off", "held": [], "holders": [], "held_cpus": 0, "queued": 0, "limits": {}}
    gate = _Gate(root / "cpus", cap)
    holders = gate.holders()
    limits = {}
    for path in sorted((root / "limits").glob("*")) if (root / "limits").is_dir() else ():
        other = _Gate(path, 0)
        limits[path.name] = {"held": sum(h["cpus"] for h in other.holders()), "queued": len(other.queue())}
    return {"capacity": cap, "pool": str(root), "held": sorted(h["label"] for h in holders),
            "holders": holders, "held_cpus": sum(h["cpus"] for h in holders), "queued": len(gate.queue()),
            "limits": limits}  # fmt: skip


if __name__ == "__main__":
    print(json.dumps(status(), indent=2))
