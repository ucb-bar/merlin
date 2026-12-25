"""Cross-process Verilator admission waits its turn, off the program's clock, and releases reservations."""

import multiprocessing
import queue
import time
from contextlib import contextmanager

import pytest

from merlin.targetgen import rtl_simulator_execution as execution
from merlin.targetgen import rtl_simulator_slot as slots


def _take_slot(root, result):
    with slots.verilator_slot(root):
        result.put("acquired")


def test_other_process_waits_until_the_slot_is_released(tmp_path, monkeypatch):
    monkeypatch.setattr(slots, "capsule_worker_cap", lambda _: 1)
    root = tmp_path / "slots"
    context = multiprocessing.get_context("fork")
    result = context.Queue()
    process = context.Process(target=_take_slot, args=(root, result))
    with slots.verilator_slot(root):
        process.start()
        with pytest.raises(queue.Empty):
            result.get(timeout=0.5)
    assert result.get(timeout=5) == "acquired"
    process.join(timeout=5)
    assert process.exitcode == 0


def test_waiting_for_a_slot_leaves_the_program_its_whole_time_limit(tmp_path, monkeypatch):
    @contextmanager
    def busy():
        time.sleep(0.3)
        yield

    monkeypatch.setattr(execution, "verilator_slot", busy)
    monkeypatch.setattr(execution, "verify_selected", lambda *_: {"execution_identity": "same"})
    selected = execution.SimulatorExecution(None, "verilator", "fixture", 0.2)
    result = execution.run_verified(selected, lambda remaining: {"remaining": remaining})
    assert 0 < result["remaining"] <= 0.2
    assert result["timing"]["oracle_wait_s"] >= 0.3


def test_foreign_or_public_slot_directory_is_refused(tmp_path):
    root = tmp_path / "public"
    root.mkdir(mode=0o755)
    with pytest.raises(RuntimeError, match="not private"):
        with slots.verilator_slot(root):
            pytest.fail("public directory admitted")


def test_symlink_slot_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(slots, "capsule_worker_cap", lambda _: 1)
    root = tmp_path / "slots"
    root.mkdir(mode=0o700)
    (root / "slot_0.lock").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(OSError):
        with slots.verilator_slot(root):
            pytest.fail("symlink admitted")


def test_operation_failure_releases_slot(tmp_path, monkeypatch):
    monkeypatch.setattr(slots, "capsule_worker_cap", lambda _: 1)
    root = tmp_path / "slots"
    with pytest.raises(ValueError, match="failed operation"):
        with slots.verilator_slot(root):
            raise ValueError("failed operation")
    with slots.verilator_slot(root):
        pass
