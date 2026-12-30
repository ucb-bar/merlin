"""Replay the request selector itself, independent of arbitration and cache timing."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.hardware.read_packets import GreedyReads
from tests.integration.contracts.chisel import build, pinned_sources, template

HARNESS = Path(__file__).parent / "read_reference"


def source(design, variable, beat_bytes, config):
    root = os.environ.get(variable)
    if not root:
        pytest.skip(f"set {variable} to the pinned source checkout")
    path = Path("examples/designs") / design
    pin = json.loads((path / "provenance/sources.json").read_text())["sources"]["read_selection"]
    sources = pinned_sources(root, pin)
    assert f"dma_buswidth = {beat_bytes * 8}," in sources[config]
    assert "dma_maxbytes = 64," in sources[config]
    assert "aligned_to = 1," in sources[config] or "aligned_to: Int = 1," in sources["GemminiConfigs"]
    assert "val dataBits = dma_buswidth" in sources["Scratchpad"]
    assert "new StreamReader(config, max_in_flight_mem_reqs, dataBits, maxBytes," in sources["Scratchpad"]
    assert "val beatBytes = beatBits / 8" in sources["DMA"]
    mover = load_design(path / "spec").software["transfers"]["dma"]
    return sources, GreedyReads.parse(mover["read_packets"])


def test_selector_matches_both_pinned_stream_readers(tmp_path):
    narrow, a = source("gemmini", "MERLIN_TEST_DMA_SOURCE", 16, "Configs")
    wide, b = source("mx_gemmini", "MERLIN_EXT_MX_GEMMINI", 64, "ConfigsMx")
    # Identical selection circuit, shifted one line in the second revision.
    assert narrow["DMA"].splitlines()[168:203] == wide["DMA"].splitlines()[169:204]
    assert narrow["Util"] == wide["Util"]
    (tmp_path / "Probe.scala").write_text(template(HARNESS / "ReadProbe.scala.in", narrow))
    build(tmp_path, HARNESS, "probe.Emit", "ReadProbe")
    rows = subprocess.check_output([tmp_path / "objReadProbe/VReadProbe"], text=True).splitlines()
    assert len(rows) == 4096
    for index, row in enumerate(rows):
        address, remaining, *fields = map(int, row.split())
        assert (address % 64, remaining - 1) == divmod(index, 64)
        assert tuple(fields[:4]) == a.packet(address, remaining)
        assert tuple(fields[4:]) == b.packet(address, remaining)
