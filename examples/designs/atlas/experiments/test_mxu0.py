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


def test_basic_capsule_grading_tier(tmp_path, monkeypatch):
    atlas_bin = os.environ.get("MERLIN_TEST_ATLAS_BIN")
    if not atlas_bin:
        pytest.skip("set MERLIN_TEST_ATLAS_BIN and the pinned Penguin bindings")
    import numpy as np
    from merlin.agent.architect import Architect
    from merlin.agent.config import load_config
    from merlin.contracts import load_design
    from merlin.testgen.quantization.floating import capture
    from mxu0_loop import SPEC, prepare
    from quantized_tile import _virtual

    monkeypatch.setenv("MERLIN_ATLAS_BIN", atlas_bin)
    design = load_design(SPEC)
    capsule, trial = tmp_path / "capsule", tmp_path / "trial"
    capture(design, "mxu0_matmul", capsule)
    prepare(capsule, trial)
    starter = trial / "starter"
    run = trial / "run"
    run.mkdir()
    grader = Architect(load_config(trial / "config.json", run_dir=run)).grader
    empty = grader.grade(starter, 0, run)
    assert not empty.passed and "MXU0 mapping required" in empty.summary

    _, _, reference = _virtual(design, capsule)
    compute, = (line for line in reference.splitlines() if '"atlas.virtual_mxu_matmul"' in line)
    (starter / "tools/mapping.py").write_text(f"def select_compute(context):\n    return {compute!r}\n")
    correct = grader.grade(starter, 1, run)
    assert correct.passed, correct.summary
    assert correct.metrics["checked_words"] == 1024 and correct.metrics["guard_bytes"] == 64

    with np.load(capsule / "tensors.npz") as data:
        tensors = dict(data)
    tensors["result_bf16"][0, 0] ^= 1
    np.savez(capsule / "tensors.npz", **tensors)
    wrong = grader.grade(starter, 2, run)
    assert not wrong.passed and "1 bytes differ" in wrong.summary
