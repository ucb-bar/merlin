"""Run one synchronous oracle call under hardware-byte and simulator-slot checks."""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from .rtl_simulator_pin import verify_selected
from .rtl_simulator_slot import verilator_slot


@dataclass(frozen=True)
class SimulatorExecution:
    """The selected backend and execution policy for one oracle call."""

    backend: Any
    engine: str
    target: str
    timeout: float
    unavailable: type[Exception] = RuntimeError


def run_verified(execution: SimulatorExecution, operation):
    """Reopen an optional hardware pin around an operation; its time limit starts once a simulator is free."""
    started = time.monotonic()
    backend, engine, target = execution.backend, execution.engine, execution.target
    timeout, unavailable = execution.timeout, execution.unavailable
    with verilator_slot() if engine == "verilator" else nullcontext():
        admitted = time.monotonic()
        binding = verify_selected(backend, engine, target) if engine != "spike" else None
        remaining = timeout - (time.monotonic() - admitted)
        if remaining <= 0:
            raise unavailable("RTL simulator verification exhausted the capsule deadline")
        result = operation(remaining)
        if binding is not None:
            after = verify_selected(backend, engine, target)
            if binding["execution_identity"] != after["execution_identity"]:
                raise unavailable("RTL simulator provenance changed during execution")
            if isinstance(result.get("oracle"), dict):
                result["oracle"]["provenance"] = binding
        if engine == "verilator":
            timing = result.setdefault("timing", {})
            timing["oracle_wait_s"] = float(timing.get("oracle_wait_s") or 0) + admitted - started
        return result
