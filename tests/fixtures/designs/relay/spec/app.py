"""Capture the common workloads so host-only regions remain visible."""

from merlin.contracts.applications import Capture, pending_accuracy, workloads
from merlin.contracts.views import Application


def application() -> Application:
    return workloads(
        "relay", probes=Capture.standard(), acceptance=pending_accuracy(),
        unresolved=("Only the active-lane mathematical interface is available.",),
    )
