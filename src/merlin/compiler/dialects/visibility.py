"""Shared visibility vocabulary for the core compiler dialects."""

from __future__ import annotations

from xdsl.utils.str_enum import StrEnum


class Visibility(StrEnum):
    """DSE variant tag carried by contract, schedule and Interface IR."""

    BASELINE = "baseline"
    SOFTWARE_VISIBLE = "software_visible"
    HARDWARE_MANAGED = "hardware_managed"
    ORACLE = "oracle"
