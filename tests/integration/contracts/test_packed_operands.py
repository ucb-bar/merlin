"""Verify live codebook packing against an independently pinned upstream release."""

import os
import sys
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen.workload.study_quantization import _logical_shapes, _padded_operands


@pytest.mark.skipif(not os.getenv("MERLIN_PREP_MXQ"), reason="set MERLIN_PREP_MXQ to the MXQuant source archive (mxquant-47f6ba3.tar.gz) or a checkout containing that commit")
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


@pytest.mark.skipif(not os.getenv("MERLIN_PREP_MXQ"), reason="set MERLIN_PREP_MXQ to the MXQuant source archive (mxquant-47f6ba3.tar.gz) or a checkout containing that commit")
def test_saved_graph_preserves_the_logical_codebook_depth(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    pytest.importorskip("m2m.quantize.authored")
    from merlin.compiler.quantization.torchao import FloatingTileQuantization
    from merlin.testgen.quantization.block_reference import encode_packed
    from merlin.testgen.quantization.mxquant import MXQuantSource
    from merlin.testgen.workload.contraction_tiles import check_exported_product
    from merlin.testgen.workload.study_quantization import _export_authored, _matmul
    from merlin.testgen.workload.tile_references import mx_packed_tile, register_tile

    design = load_design("examples/designs/mx_gemmini/spec")
    mapping = "matmul_fp6_lut"
    adapter = FloatingTileQuantization(design, mapping)
    sig = adapter.signature
    m, n, k = sig.mnk
    kind = "mxq_mxfp6_lut"
    identity = register_tile(adapter.recipe, dict(unit=design.name, kind=kind, lanes=sig.lane_precision,
                                                  output_shape=(m, n), depth=k))
    evaluate = mx_packed_tile(sig.lane_precision, kind, depth=k, shape=(m, n))
    shape = (m, k - 1, n)
    args = _padded_operands(sig, shape, [mapping, shape], pad_reduction=False)
    padded = _padded_operands(sig, shape, [mapping, shape])
    with MXQuantSource.read(os.environ["MERLIN_PREP_MXQ"]).activate(tmp_path / "upstream"):
        operands, _ = encode_packed(sig, adapter.scale, *args)
        wrong, _ = encode_packed(sig, adapter.scale, *padded)
        expected = evaluate(*operands).view(torch.uint16).numpy()
        folder = tmp_path / "authored"
        _export_authored(_matmul(), args, adapter.quantizer(), folder)
        path = folder / "program.pt2"
        result = check_exported_product(path, identity, args, operands, expected)
        assert result["operand_bytes"] == sum(x.nbytes for x in operands)
        with pytest.raises(ValueError, match="packed operands"):
            check_exported_product(path, identity, args, wrong, expected)
        with pytest.raises(ValueError, match="tile contract"):
            check_exported_product(path, (*identity[:-1], "wrong"), args, operands, expected)
        with pytest.raises(ValueError, match="BF16"):
            check_exported_product(path, identity, args, operands, expected ^ 1)
        # A second draw at the same logical depth must use the new input data.
        live = _padded_operands(sig, shape, ["second", shape], pad_reduction=False)
        changed, _ = encode_packed(sig, adapter.scale, *live)
        assert not torch.equal(changed[0], operands[0])
        check_exported_product(path, identity, live, changed, evaluate(*changed).view(torch.uint16).numpy())


def test_codebook_quantizer_rejects_an_out_of_tile_reduction():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.compiler.quantization.torchao import FloatingTileQuantization
    from merlin.testgen.workload.study_quantization import _matmul

    design = load_design("examples/designs/mx_gemmini/spec")
    adapter = FloatingTileQuantization(design, "matmul_fp6_lut")
    m, n, k = adapter.signature.mnk
    for depth in (0, k + 1):
        args = torch.ones(m, depth), torch.ones(depth, n)
        with pytest.raises(ValueError, match="reduction depth"):
            rewrite(torch.export.export(_matmul(), args), adapter.quantizer())
