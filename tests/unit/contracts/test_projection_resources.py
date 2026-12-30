"""Independent packed resources, source pin and feature qualification checks."""

from dataclasses import replace

import pytest

from merlin.contracts.hardware.profile import Selection
from merlin.contracts.hardware.qualification import (
    ModelLimit,
    Resources,
    Sources,
    lines,
)
from merlin.contracts.hardware.windows import ProductWindows


def test_projection_and_storage_windows():
    banks = ProductWindows(
        group=12, alignment=4, scale_elements_per_half=200, codebook_tables=10, result="float", result_bytes=4
    )
    projection = banks.projection(6, 4, multiple_of_eight=False)
    assert projection["m_and_n_multiple"] == 24
    assert projection["scale_layouts"] == {"a": "[K/12][M]", "b": "[K/12][N]"}
    assert projection["row_pitch_bytes"]["store"] == "4 * elements_per_byte * N"
    assert projection["loop_storage"]["codebook_tables_per_half"] == 5
    assert projection["buffer_alignment"]["float_output_bytes"] == 4
    with pytest.raises(ValueError, match="equal halves"):
        replace(banks, codebook_tables=3)
    with pytest.raises(ValueError, match="bits per code"):
        banks.projection(9, 3, multiple_of_eight=False)


def test_geometry_and_resources_require_exact_types():
    selected = Selection("board", "a" * 64, {"width": 1}, {"fast": True, "cores": {"lanes": 3}})
    matched = Resources(selected)
    assert matched.has_geometry(width=1)
    assert not matched.has_geometry(width=1, height=1)
    assert not matched.has_geometry(width=True)
    assert matched.provides(fast=True)
    assert not matched.provides(fast=1)
    assert matched.resource_count("cores", "lanes") == 3
    assert matched.resource_count("other", "lanes") == 0


def test_source_citations_and_model_pins():
    source = Sources("tiny", "a" * 10, "rtl/units")
    assert source.file("core.sv") == "rtl/units/core.sv"
    assert source.cite("lane order", lines("core.sv", (10, 20))) == "tiny aaaaaaaaaa core.sv:10-20 (lane order)"
    with pytest.raises(ValueError, match="relative"):
        source.file("../escape")
    with pytest.raises(ValueError, match="range"):
        source.cite("invalid", ("core.sv", ((22, 19),)))
    limits = ModelLimit("functional", "run.json#entries/0")
    data = limits.record(width=7, pins={"device": "b" * 64})["functional"]
    assert data["width"] == 7 and data["device_sha256"] == "b" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        limits.record(width=7, pins={"device": "v1"})
