"""Requested workload captures. Device placement is checked separately."""

from merlin.contracts.applications import Capture
from merlin.contracts.views import Application


def application() -> Application:
    return Capture.unqualified("rvv", "Only integer vector slices have framework probes.")
