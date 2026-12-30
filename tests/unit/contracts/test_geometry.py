"""A three-bank pixel store and a four-entry register file with a two-channel link."""

import pytest

from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.geometry import Geometry, PhysicalStorage
from merlin.contracts.hardware.storage import SRAM, BankedMemory


def test_non_power_of_two_store_and_link():
    g = Geometry(rows_per_fetch=3, cuts=(0, 2))
    g.lines("pixels", BankedMemory(120, 3, 4, "storage.pix"))
    g.registers("color", count=4, banks=2, rows=3, row_bytes=5)
    g.tagged_link("fetch", channels=2, inflight=8, beat_bytes=4, max_bytes=128)
    g.rows("mask", SRAM(33, None, 3, "storage.bits"))
    g.rows("alpha", BankedMemory(120, 3, 4, "storage.a"))
    result = g.export("camera", platform={"clock": "image"}, domains={"rows_per_fetch": (1, 3)}, unresolved=())
    constants = result["constants"]
    assert result["parameters"]["clock"] == "image" and "CLOCK" not in constants
    assert constants["CUTS"] == [0, 2]
    assert constants["PIXELS_LINES"] == 30
    assert constants["PIXELS_LINE_MASK"] == 31
    assert constants["PIXELS_BYTE_MASK"] == 127
    assert constants["PIXELS_BANK_BITS"] == 2
    assert constants["COLOR_BANK_ROWS"] == 6
    assert constants["COLOR_INDEX_MASK"] == 3
    assert constants["FETCH_SOURCE_BITS"] == 3
    assert constants["MASK_ROWS"] == 11 and "MASK_BANKS" not in constants
    assert constants["ALPHA_BANK_BYTES"] == 40
    with pytest.raises(ValueError, match="repeated"):
        g.lines("pixels", BankedMemory(120, 3, 4, "storage.duplicate"))
    with pytest.raises(ValueError, match="shadows"):
        g.export("camera", platform={}, domains={}, unresolved=(), PIXELS_LINES=1)
    with pytest.raises(ValueError, match="link source ID"):
        g.tagged_link("read", channels=1, inflight=7, beat_bytes=4, max_bytes=16)
    with pytest.raises(ValueError, match="equal banks"):
        g.registers("scratch", count=4, banks=3, rows=5, row_bytes=8)


def test_same_logical_file_generates_extractor_and_reference_paths():
    v = Symbols()
    store = PhysicalStorage()
    store.bind("raw", "Device/camera:frames", copies=2, row_bytes=v.width, rows=v.lines, optional=True)
    store.bind("swap", "storage.mem", instance="Device/out", row_bytes=4)
    assert store.selectors == ("Device/camera:frames0", "Device/camera:frames1")
    assert store.files["raw"]["rtl"] == [
        "register_array.Device.camera.frames0",
        "register_array.Device.camera.frames1",
    ]
    assert store.files["swap"]["instance"] == "Device/out"
    assert store.files["raw"]["allow_missing"]
    with pytest.raises(ValueError, match="distinct"):
        store.bind("raw", "bad", row_bytes=1)
    with pytest.raises(ValueError, match="PATH:STEM"):
        store.bind("gray", "foo:", row_bytes=1)
    with pytest.raises(ValueError, match="copies"):
        store.bind("yuv", "foo:bar", copies=0, row_bytes=1)


@pytest.mark.parametrize("name", ["gemmini", "atlas", "mx_gemmini"])
def test_offline_extractor_matches_author_declaration(name):
    from importlib import import_module
    from pathlib import Path

    from merlin.tools.circt.configuration import rtl_declaration

    config = import_module(f"examples.designs.{name}.spec.config")
    root = Path(__file__).resolve().parents[3] / "examples/designs" / name
    assert rtl_declaration(name, root)[1] == config.CIRCT.record()
