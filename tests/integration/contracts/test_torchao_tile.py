from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design


ATLAS = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_exported_linear_uses_live_inputs_and_pads_all_three_axes(mapping):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao.float8.float8_utils")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.oot.repository.torchao_adapter import build_quantizer

    design = load_design(ATLAS)
    model = torch.nn.Linear(33, 34)
    with torch.no_grad():
        model.weight.copy_(torch.eye(34, 33))
        model.bias.fill_(0.5)
    inputs = (torch.ones(33, 33),)
    source = torch.export.export(model, inputs)
    quantizer = build_quantizer(ATLAS, mapping, design_sha256=design.sha256, model=source, calibration_inputs=inputs)
    graph, _ = rewrite(source, quantizer)
    deployed = torch.export.export(graph, inputs)
    assert sum(node.target == torch.ops.merlin_contract.tile.default for node in deployed.graph.nodes) == 8
    for x in (inputs[0], -inputs[0], torch.eye(33)):
        assert torch.equal(deployed.module()(x), model(x))
    with pytest.raises(ValueError, match="example inputs"):
        build_quantizer(ATLAS, mapping, design_sha256=design.sha256, model=source)
    other = torch.export.export(model, (torch.ones(1, 33),))
    with pytest.raises(ValueError, match="same operand shapes"):
        rewrite(other, quantizer)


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
