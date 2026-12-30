"""Capture the common workloads so host-only regions remain visible."""

from merlin.contracts.applications import Capture
from merlin.contracts.views import Application


def application() -> Application:
    return Capture.unqualified("relay", "Only the active-lane mathematical interface is available.")
