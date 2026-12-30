from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design


ATLAS = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"


def test_atlas_torchao_rule_checks_hardware_domain():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    pytest.importorskip("m2m.quantize.authored")
    from m2m.quantize.authored import rewrite
    from merlin.compiler.quantization.torchao import FloatingTileQuantization

    class Product(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    adapter = FloatingTileQuantization(load_design(ATLAS), "mxu0_matmul")
    narrow = torch.ones(32, 16), torch.ones(16, 32)
    with raises(ValueError, contains="expected logical CPU FP32 operand"):
        rewrite(torch.export.export(Product(), narrow), adapter.quantizer())

    lhs = torch.zeros(32, 32)
    boundary = adapter.profile["flush_below"]
    lhs[0, :4] = torch.tensor([boundary / 2, -boundary / 2, boundary, 448.0])
    packed, _ = adapter.encode(lhs, lhs)
    assert packed[0, :4].view(torch.uint8).tolist() == [0, 128, 8, 126]
    lhs[0, 0] = float("inf")
    with raises(RuntimeError, contains="requires finite inputs"):
        adapter.encode(lhs, lhs)


@pytest.mark.parametrize("high, maximum", [(14, 240), (15, 448)])
def test_finite_operand_witness_follows_the_declared_domain(tmp_path, high, maximum):
    pytest.importorskip("torchao")
    pytest.importorskip("m2m")
    import numpy as np
    from merlin.compiler.discovery.finite_certificate import finite_tile_certificate
    from merlin.compiler.discovery.finite_dot import finite_dot_candidates
    from merlin.compiler.frontend import ir
    from merlin.contracts.numerics.recipes import floating_recipe
    from merlin.testgen.quantization.floating import capture

    design = load_design(ATLAS)
    domain = [1, high]
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = domain
    capture(design, "mxu0_matmul", tmp_path)
    module = ir.parse((tmp_path / "program.mlir").read_text())
    candidate, = finite_dot_candidates(design, module)
    left, right = candidate["operand_proofs"]
    for witness in (left, right):
        assert witness["exponent_range"] == domain
        assert witness["max_units"] == maximum << 149

    with np.load(tmp_path / "tensors.npz") as data:
        a, b = data["lhs_fp8"], data["rhs_fp8"]
        assert any(((x & 0x78) == 0x78).any() for x in (a, b)) == (high == 15)
        finite_tile_certificate(floating_recipe(design, "mxu0_matmul"), a, b, data["result_bf16"])


@pytest.mark.parametrize("high,last", [(14, 0x77), (15, 0x7e)])
def test_raw_operand_domain(high, last):
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    design = load_design(ATLAS)
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = [1, high]
    signatures = virtual_tile_signatures(design)
    tile = signatures["mxu0_matmul"]
    for code in range(256):
        if (code & 127) <= last:
            tile.check_finite_operand(bytes([code]))
        else:
            with raises(ValueError, contains="operand domain"):
                tile.check_finite_operand(bytes([0, code]))
    with raises(ValueError, contains="no proved"):
        signatures["mxu1_matmul"].check_finite_operand(b"\0")
