"""The host-wide CPU allowance (merlin.common.cpu_pool): across processes, by priority, without leaks or deadlocks."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from merlin.common import cpu_pool

SRC = str(Path(cpu_pool.__file__).resolve().parents[2])


def _spawn(code: str, env: dict | None = None, **kwargs) -> subprocess.Popen:
    environment = {**os.environ, "PYTHONPATH": SRC, **(env or {})}
    prelude = "import sys, time, os\nfrom merlin.common import cpu_pool\n"
    return subprocess.Popen([sys.executable, "-c", prelude + code], env=environment, text=True, **kwargs)


def _until(predicate, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_capacity_and_priority_come_from_the_host_and_the_environment(monkeypatch):
    monkeypatch.delenv(cpu_pool.CPUS_ENV, raising=False)
    assert cpu_pool.capacity() == len(os.sched_getaffinity(0))
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "3")
    assert cpu_pool.capacity() == 3
    monkeypatch.delenv(cpu_pool.PRIORITY_ENV, raising=False)
    assert cpu_pool.priority() == cpu_pool.GRADE and cpu_pool.priority(cpu_pool.PREPARE) == cpu_pool.PREPARE
    for raw, level in (("check", cpu_pool.CHECK), ("CHECK", cpu_pool.CHECK), ("Prepare", cpu_pool.PREPARE),
                       ("0", cpu_pool.AGENT), ("7", 7), ("urgent", cpu_pool.GRADE), ("-2", 0)):  # fmt: skip
        monkeypatch.setenv(cpu_pool.PRIORITY_ENV, raw)
        assert cpu_pool.priority() == level, raw
    assert cpu_pool.priority(environ={cpu_pool.PRIORITY_ENV: "agent"}) == cpu_pool.AGENT
    monkeypatch.setenv(cpu_pool.PRIORITY_ENV, "CHECK")  # a slot that names no priority takes the environment's
    with cpu_pool.slot(label="mine"):
        assert cpu_pool.status()["holders"][0]["priority"] == cpu_pool.CHECK


def test_the_priority_file_lowers_a_class_and_never_raises_it(tmp_path, monkeypatch):
    path = tmp_path / "class"
    env = {cpu_pool.PRIORITY_ENV: "grade", cpu_pool.PRIORITY_FILE_ENV: str(path)}
    assert cpu_pool.priority(environ=env) == cpu_pool.GRADE  # no file (yet): the variable alone
    path.write_text("CHECK\n")
    assert cpu_pool.priority(environ=env) == cpu_pool.CHECK
    path.write_text("agent")  # the file can lower a class, never raise it
    assert cpu_pool.priority(environ=env) == cpu_pool.GRADE
    assert cpu_pool.priority(environ={**env, cpu_pool.PRIORITY_ENV: "check"}) == cpu_pool.CHECK
    monkeypatch.setenv(cpu_pool.PRIORITY_ENV, "grade")
    monkeypatch.setenv(cpu_pool.PRIORITY_FILE_ENV, str(path))
    path.write_text("check")  # read at every request: a running process's next slot takes the new class
    with cpu_pool.slot(label="demoted"):
        assert cpu_pool.status()["holders"][0]["priority"] == cpu_pool.CHECK


def test_processes_together_never_hold_more_than_the_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "2")
    log = tmp_path / "log"
    code = ("with cpu_pool.slot(label='p'):\n"
            f"    open({str(log)!r}, 'a').write(f'+ {{time.monotonic()}}\\n')\n"
            f"    time.sleep(0.4)\n"
            f"    open({str(log)!r}, 'a').write(f'- {{time.monotonic()}}\\n')\n")  # fmt: skip
    procs = [_spawn(code) for _ in range(5)]
    assert all(p.wait(60) == 0 for p in procs)
    events = sorted((float(t), sign) for sign, t in (line.split() for line in log.read_text().splitlines()))
    running = peak = 0
    for _, sign in sorted(events, key=lambda e: (e[0], e[1] == "+")):  # an end before a start at the same instant
        running += 1 if sign == "+" else -1
        peak = max(peak, running)
    assert peak == 2 and running == 0
    assert cpu_pool.status()["held_cpus"] == 0 and cpu_pool.status()["queued"] == 0


def test_background_work_leaves_reserved_cpu_for_an_interactive_check(monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "3")
    monkeypatch.setenv(cpu_pool.BACKGROUND_RESERVE_ENV, "1")
    code = "with cpu_pool.slot(3):\n    print(cpu_pool.held(), flush=True)\n    sys.stdin.readline()\n"
    grader = _spawn(code, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert grader.stdout.readline().strip() == "2"
        with cpu_pool.slot(priority=cpu_pool.AGENT, timeout=1):
            assert cpu_pool.status()["held_cpus"] == 3
    finally:
        grader.communicate("done\n", timeout=5)


def test_waiters_in_other_processes_are_served_by_priority_then_arrival(tmp_path, monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "1")
    log = tmp_path / "order"
    code = ("level = int(sys.argv[-1])\n"
            "with cpu_pool.slot(priority=level, label=str(level)):\n"
            f"    open({str(log)!r}, 'a').write(sys.argv[-1] + '\\n')\n")  # fmt: skip
    procs = []
    with cpu_pool.slot(label="parent"):
        assert cpu_pool.status()["held"] == ["parent"]
        for n, level in enumerate((cpu_pool.CHECK, cpu_pool.PREPARE, cpu_pool.GRADE, cpu_pool.AGENT, cpu_pool.GRADE)):
            env = {**os.environ, "PYTHONPATH": SRC}
            procs.append(subprocess.Popen([sys.executable, "-c", "import sys, time\nfrom merlin.common import "
                                           "cpu_pool\n" + code, str(level)], env=env, text=True))  # fmt: skip
            _until(lambda n=n: cpu_pool.status()["queued"] == n + 1)
    assert all(p.wait(60) == 0 for p in procs)
    assert log.read_text().split() == ["0", "1", "1", "2", "3"]


def test_threads_are_served_in_order_and_only_the_first_reads_the_queue(monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "1")
    served, readers, queue = [], [], cpu_pool._Gate.queue
    monkeypatch.setattr(cpu_pool._Gate, "queue", lambda gate: readers.append(threading.get_ident()) or queue(gate))

    def one(index):
        with cpu_pool.slot(priority=cpu_pool.CHECK if index % 2 else cpu_pool.GRADE):
            served.append(index)

    threads = [threading.Thread(target=one, args=(index,)) for index in range(12)]
    with cpu_pool.slot():
        for count, thread in enumerate(threads, 1):
            thread.start()
            _until(lambda: cpu_pool.status()["queued"] == count)
        readers.clear()
        time.sleep(4 * cpu_pool.DEEP_POLL_S)
        assert set(readers) == {threads[0].ident}
        child = os.fork()
        if child == 0:
            os._exit(bool(cpu_pool._waiting))
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    for thread in threads:
        thread.join(20)
    assert served == [*range(0, 12, 2), *range(1, 12, 2)]


def test_a_nested_request_reuses_the_held_slot_in_the_thread_its_workers_and_its_children(tmp_path, monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "1")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)  # exercise the default in child_env
    with cpu_pool.slot(label="outer"):
        assert cpu_pool.held() == 1
        with cpu_pool.slot(timeout=0.5):  # would never be served: the outer block holds the only slot
            assert cpu_pool.status()["held_cpus"] == 1
        seen = []
        worker = threading.Thread(target=cpu_pool.carry(lambda: seen.append((cpu_pool.held(), _try(1)))))
        worker.start()
        worker.join()
        assert seen == [(1, True)]
        env = cpu_pool.child_env()
        assert env[cpu_pool.HELD_ENV] == "1" and env["OMP_NUM_THREADS"] == "1"
        child = _spawn("with cpu_pool.slot(timeout=2):\n    print(cpu_pool.held())\n", env, stdout=subprocess.PIPE)
        assert child.communicate(timeout=30)[0].strip() == "1" and child.returncode == 0
    # A thread that is not handed the slot queues for its own.
    with cpu_pool.slot(label="outer"):
        outcome = []
        thread = threading.Thread(target=lambda: outcome.append(_try(1)))
        thread.start()
        thread.join()
        assert outcome == [False]


def test_a_killed_holder_or_waiter_leaves_nothing_behind(monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "1")
    holder = _spawn("with cpu_pool.slot(label='doomed'):\n    print('held', flush=True)\n    time.sleep(120)\n",
                    stdout=subprocess.PIPE)  # fmt: skip
    assert holder.stdout.readline().strip() == "held"
    assert cpu_pool.status()["held"] == ["doomed"]
    waiter = _spawn("with cpu_pool.slot(label='waiting'):\n    time.sleep(120)\n")
    _until(lambda: cpu_pool.status()["queued"] == 1)
    waiter.send_signal(signal.SIGKILL)
    holder.send_signal(signal.SIGKILL)
    holder.wait(10), waiter.wait(10)
    with cpu_pool.slot(timeout=5, label="after"):
        found = cpu_pool.status()
        assert (found["held"], found["held_cpus"], found["queued"]) == (["after"], 1, 0)


def test_a_named_limit_caps_concurrency_host_wide(tmp_path, monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "8")
    running, peak, lock = [0], [0], threading.Lock()

    def one():
        with cpu_pool.limit("verilator/gemmini", 2, label="sim"), cpu_pool.slot():
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.1)
            with lock:
                running[0] -= 1

    threads = [threading.Thread(target=one) for _ in range(6)]
    for t in threads:
        t.start()
    with cpu_pool.limit("verilator/gemmini", 2):
        assert "verilator-gemmini" in cpu_pool.status()["limits"]
    for t in threads:
        t.join()
    assert peak[0] == 2


def test_a_request_for_several_cpus_holds_that_many(monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "4")
    with cpu_pool.slot(3, label="wide"):
        assert cpu_pool.status()["held_cpus"] == 3 and cpu_pool.child_env({})["MKL_NUM_THREADS"] == "3"
        assert cpu_pool.status()["holders"][0]["cpus"] == 3
        outcome = []
        for cpus in (2, 1):  # another thread: two more do not fit, one does
            thread = threading.Thread(target=lambda cpus=cpus: outcome.append(_try(cpus)))
            thread.start()
            thread.join()
        assert outcome == [False, True]
    assert cpu_pool.child_env({"OMP_NUM_THREADS": "7"})["OMP_NUM_THREADS"] == "7"
    assert cpu_pool.child_env({})["OMP_NUM_THREADS"] == "1" and cpu_pool.HELD_ENV not in cpu_pool.child_env({})


def _try(cpus: int) -> bool:
    try:
        with cpu_pool.slot(cpus, timeout=0.2):
            return True
    except TimeoutError:
        return False


def test_off_waits_for_nothing(monkeypatch):
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "1")
    monkeypatch.setenv(cpu_pool.POOL_ENV, "off")
    assert cpu_pool.directory() is None
    with cpu_pool.slot(), cpu_pool.limit("x", 1):
        assert _try(1) and cpu_pool.held() == 0
    assert cpu_pool.status()["pool"] == "off" and cpu_pool.status()["held_cpus"] == 0


def test_the_pool_lives_in_the_shared_cache_unless_moved(tmp_path, monkeypatch):
    from merlin.common import cache

    monkeypatch.delenv(cpu_pool.POOL_ENV, raising=False)
    assert cpu_pool.directory() == cache.root() / "cpu-pool"
    monkeypatch.setenv(cpu_pool.POOL_ENV, str(tmp_path / "pool"))
    with cpu_pool.slot():
        assert (tmp_path / "pool" / "cpus" / "slot-0").is_file()


def test_parallel_tiers_share_each_wave_before_the_next_batch():
    # Several worker threads in one process must not bury another tier's short case.
    waiters = [((level, index, f"{pid}-token"), 1, str(pid))
               for index, (level, pid) in enumerate([(1, 10), (1, 10), (1, 10), (1, 22), (1, 22), (0, 99)])]
    assert [pid for _, _, pid in cpu_pool._interleave(waiters)] == ["99", "10", "22", "10", "22", "10"]


def test_shared_pool_interleaves_candidates_before_tiers():
    # Candidate A has two tier processes, candidate B has only one.
    requests = [(1, 10, "a"), (1, 10, "a"), (1, 22, "a"), (1, 31, "b"), (1, 31, "b"), (0, 41, "c")]
    rows = []
    for index, (level, pid, owner) in enumerate(requests):
        name = f"w-{level}-{index}-1-{pid}-t.{owner}"
        rows.append((cpu_pool._key(name), 1, pid))
    assert [pid for _, _, pid in cpu_pool._interleave(rows)] == [41, 10, 31, 22, 31, 10]


def test_integration_shares_cpu_admissions_and_borrows_idle_capacity():
    def requests(n, group):
        return [((cpu_pool.GRADE, i, f"{i}-token.{group}"), 1, group) for i in range(n)]

    rows = [((cpu_pool.AGENT, 99, "99-ui"), 1, "interactive"),
            *requests(12, "author"), *requests(10, "integrate"),
            ((cpu_pool.CHECK, 1, "1-tail"), 1, "speculative")]
    order = [row[2] for row in cpu_pool._interleave(rows)]
    assert order[0] == "interactive" and order[-1] == "speculative"
    assert order[1:16].count("integrate") == 6
    assert order[21:23] == ["integrate", "integrate"]
    for group in ("author", "integrate"):
        assert cpu_pool._interleave(requests(12, group)) == requests(12, group)


def test_one_released_slot_goes_to_the_underrepresented_group():
    rows = [((cpu_pool.GRADE, 1, "4-token.integrate"), 1, "integration"),
            ((cpu_pool.GRADE, 2, "5-token"), 1, "author")]
    assert cpu_pool._interleave(rows, balance=6 * 3 - 8 * 2)[0][2] == "author"
    assert cpu_pool._interleave(rows, balance=5 * 3 - 9 * 2)[0][2] == "integration"


def test_busy_pool_tracks_both_classes_in_live_slot_files(tmp_path, monkeypatch):
    monkeypatch.setenv(cpu_pool.POOL_ENV, str(tmp_path / "pool"))
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "5")
    monkeypatch.delenv(cpu_pool.BACKGROUND_RESERVE_ENV, raising=False)
    code = "with cpu_pool.slot(2, label='held'):\n    print('ready',flush=True)\n    sys.stdin.readline()\n"
    group = _spawn(code, {cpu_pool.INTEGRATION_ENV: "1"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    jobs = []
    try:
        assert group.stdout.readline().strip() == "ready"
        assert cpu_pool.status()["holders"][0]["integration"]
        gate = cpu_pool._Gate(cpu_pool.directory() / "cpus", 5)
        with cpu_pool.slot(3, priority=cpu_pool.AGENT):
            for flag in ("1", "0"):
                jobs.append(_spawn("with cpu_pool.slot(timeout=15):\n    pass\n", {cpu_pool.INTEGRATION_ENV: flag}))
                _until(lambda: len(gate.queue()) == len(jobs))
            # With two integration slots held, the next freed slot belongs to an author.
            assert [key[2].endswith(".integrate") for key, _, _ in gate.queue()] == [False, True]
        assert all(job.wait(timeout=20) == 0 for job in jobs)
    finally:
        group.communicate("done\n", timeout=5)
        for job in jobs:
            job.wait(timeout=20)
