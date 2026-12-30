"""Requested workload captures. Device placement is checked separately."""

from merlin.contracts.applications import Capture, pending_accuracy, workloads
from merlin.contracts.views import Application


def application() -> Application:
    return workloads(
        "vortex", probes=Capture.standard(),
        acceptance=pending_accuracy(),
        unresolved=("Model capture does not establish execution by the standalone core.",),
    )
