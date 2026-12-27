"""Verify live codebook packing against an independently pinned upstream release."""

import os
import sys
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen.workload.study_quantization import _logical_shapes, _padded_operands


@pytest.mark.skipif(not os.getenv("MERLIN_PREP_MXQ"), reason="requires the pinned reference archive")
def test_paired_codebook_bytes_and_padding(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m")
    from merlin.compiler.quantization.torchao import FloatingTileQuantization
    from merlin.testgen.quantization.block_reference import encode_packed
    from merlin.testgen.quantization.mxquant import MXQuantSource

    spec = Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini/spec"
    design = load_design(spec)
    mapping = "matmul_fp6_lut"
    adapter = FloatingTileQuantization(design, mapping)
    signature = adapter.signature
    compared = wrong_depth = 0
    previous = sys.modules.get("mxq")
    with MXQuantSource.read(os.environ["MERLIN_PREP_MXQ"]).activate(tmp_path):
        for shape in _logical_shapes(signature):
            key = [mapping, shape]
            args = _padded_operands(signature, shape, key, pad_reduction=False)
            reference, _ = encode_packed(signature, adapter.scale, *args)
            live = adapter.encode(*args)
            padded = adapter.encode(*_padded_operands(signature, shape, key))
            for actual, expected, control in zip(live, reference, padded, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                compared += actual.nbytes
                wrong_depth += int(not torch.equal(expected, control))
    assert sys.modules.get("mxq") is previous
    assert compared == 39744
    assert wrong_depth > 0
