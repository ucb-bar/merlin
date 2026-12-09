"""One physical mapping with an independent numerical reference."""

import os
from pathlib import Path

import pytest

pytest.importorskip("ml_dtypes")

from mxu0 import golden, inputs, verify


def test_order_and_operand_domain():
    a, w = inputs()
    assert golden(a, w)[:2] == b"\x00\x00"  # 256 + 1 - 256
    reordered_a = a[:1] + a[2:3] + a[1:2] + a[3:]
    reordered_w = w[:1] + w[2:3] + w[1:2] + w[3:]
    assert golden(reordered_a, reordered_w)[:2] == b"\x80\x3f"  # 256 - 256 + 1
    assert golden(bytes([0x07]) * 1024, w) == bytes(2048)  # device subnormal flush
    with pytest.raises(ValueError, match="exponent 15"):
        golden(bytes([0x78]) + a[1:], w)


def test_generated_mxu0_in_rust(tmp_path):
    oot = os.environ.get("MERLIN_TEST_ATLAS_OOT")
    if not oot or not os.environ.get("MERLIN_PENGUIN_MODEL"):
        pytest.skip("set MERLIN_TEST_ATLAS_OOT and the pinned Penguin bindings for real execution")
    report = verify(Path(oot), tmp_path / "mxu0")
    assert report["engine_build"]["pinned"]
    assert report["outcome"]["passed"] and report["checked_bf16_words"] == 1024


def test_captured_programs_in_penguin(tmp_path):
    atlas_bin = os.environ.get("MERLIN_TEST_ATLAS_BIN")
    if not atlas_bin:
        pytest.skip("set MERLIN_TEST_ATLAS_BIN and the pinned Penguin bindings")
    from penguin_capsules import study

    out = tmp_path / "capsules"
    results = study(Path(atlas_bin), out)
    for name in ("basic", "tail", "rounding"):
        assert results[name]["checked_words"] == 1024 and results[name]["engine_build"]["pinned"]
    assert [len(results["fusion"][name]) for name in ("two-tiles", "row-packed")] == [2, 1]
    assert results["fusion"]["distinct_weights_refused"]
