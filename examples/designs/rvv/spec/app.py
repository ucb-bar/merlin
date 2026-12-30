"""Requested workload captures. Device placement is checked separately."""

from merlin.contracts.applications import Capture, pending_accuracy, workloads
from merlin.contracts.views import Application


def application() -> Application:
    return workloads(
        "rvv", probes=Capture.standard(),
        acceptance=pending_accuracy(),
        unresolved=("Only integer vector slices have framework probes.",),
    )
