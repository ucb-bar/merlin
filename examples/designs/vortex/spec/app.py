"""Requested workload captures. Device placement is checked separately."""

from merlin.contracts.applications import Capture
from merlin.contracts.views import Application


def application() -> Application:
    return Capture.unqualified("vortex", "Model capture does not establish execution by the standalone core.")
