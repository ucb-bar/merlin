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


@pytest.mark.parametrize("mapping, recipe", [("mxu0_matmul", "tensor"), ("mxu1_matmul", "tile_dynamic")])
def test_batched_products_preserve_heads_and_live_operands(mapping, recipe):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.compiler.quantization.torchao import module_quantizer

    class Projections(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 4)
            with torch.no_grad():
                self.linear.weight.copy_(torch.eye(4, 3))
                self.linear.bias.fill_(0.5)

        def forward(self, x, y):
            return self.linear(x), torch.bmm(x, y), torch.matmul(x[None], y[:1])

    design = load_design(ATLAS)
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "quartz"
    model = Projections()
    x = torch.stack((torch.ones(5, 3), -torch.ones(5, 3)))
    y = torch.stack((torch.eye(3, 4), torch.eye(3, 4) * 16))
    source = torch.export.export(model, (x, y))
    quantizer = module_quantizer(design, mapping, source, (x, y), variant=recipe)
    graph, _ = rewrite(source, quantizer)
    deployed = torch.export.export(graph, (x, y))
    assert sum(node.target == torch.ops.merlin_contract.tile.default for node in deployed.graph.nodes) == 5
    for args in ((x, y), (-x * 8, -y / 2)):
        for actual, expected in zip(deployed.module()(*args), model(*args), strict=True):
            assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="same operand shapes"):
        rewrite(torch.export.export(model, (x[:1], y[:1])), quantizer)


def test_projection_preserves_pixel_order_and_refuses_other_convolutions():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.compiler.quantization.torchao import is_product, module_quantizer

    model = torch.nn.Conv2d(3, 4, 1)
    with torch.no_grad():
        model.weight.copy_(torch.eye(4, 3).reshape(4, 3, 1, 1))
        model.bias.copy_(torch.arange(4))
    x = torch.arange(2 * 3 * 3 * 7).reshape(2, 3, 3, 7).float() % 13
    source = torch.export.export(model, (x,))
    quantizer = module_quantizer(load_design(ATLAS), "mxu1_matmul", source, (x,), variant="tile_dynamic")
    graph, _ = rewrite(source, quantizer)
    deployed = torch.export.export(graph, (x,)).module()
    for image in (x, -x * 2):
        assert torch.equal(deployed(image), model(image))
    for layer in (torch.nn.Conv2d(3, 4, 3), torch.nn.Conv2d(3, 4, 1, stride=2), torch.nn.Conv2d(3, 3, 1, groups=3)):
        other = torch.export.export(layer, (x,))
        assert not any(map(is_product, other.graph.nodes))
        with pytest.raises(ValueError, match="no candidate matched"):
            rewrite(other, quantizer)


def test_attention_binds_a_live_scale_to_each_operand_and_preserves_empty_rows():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.compiler.quantization.anchored import scaling
    from merlin.compiler.quantization.torchao import module_quantizer

    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    design = load_design(ATLAS)
    for view in (design.software, design.numerics, design.isa, design.application, design.configuration):
        view["target"] = "quartz"
    mapping = "mxu1_matmul"
    q = torch.tensor([[[[1.875, -.5], [0., 0.], [0., 1.5]], [[1., .25], [0., 0.], [0., .75]]]])
    k = torch.tensor([[[[1., .5], [3.875, 2.], [0., -1.]], [[1., 3.], [2., -2.], [0., 4.]]]])
    v = torch.tensor([[[[.14, -.984375], [.87, 0.], [.75, .3]], [[.1, -.375], [1., 0.], [-.75, .3]]]])
    mask = torch.tensor([[True, True, False], [False] * 3, [True] * 3])
    inputs = q, k, v, mask
    source = torch.export.export(Attention(), inputs)
    # Independent BF16 words from atlas-torchao eea3faee, head scales and model47 on the changed inputs.
    for recipe, first in (("tile_static", [[17109, 49404], [0, 0], [17090, 49537]]),
                          ("tile_dynamic", [[17121, 49280], [0, 0], [17090, 49557]])):
        quantizer = module_quantizer(design, mapping, source, inputs, variant=recipe)
        graph, notes = rewrite(source, quantizer)
        assert [s["role"] for s in notes] == ["qk", "pv"]
        deployed = torch.export.export(graph, inputs).module()
        words = deployed(q / 128, k * 128, v * 128, mask).bfloat16().view(torch.uint16)
        assert words.tolist() == [[first, [[17031, 49624], [0, 0], [49744, 16608]]]]
    assert any(n.target == torch.ops.aten.scaled_dot_product_attention.default for n in source.graph.nodes)
    design.reduction_policy(mapping)["scale"]["recipes"]["tile_static"]["attention"]["probability"] = True
    with pytest.raises(ValueError, match="probability scale"):
        scaling(design, mapping, recipe="tile_static")


def test_in_place_scaling_before_a_mask_preserves_attention_roles():
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.quantize.attention")
    from merlin.compiler.quantization.dataflow import attention_products

    class Scores(torch.nn.Module):
        def forward(self, q, k, v, mask, axis):
            scores = (q @ k).mul_(0.125)
            masked = torch.where(mask, scores.float(), torch.finfo(scores.dtype).min)
            return masked.softmax(axis).float() @ v

    inputs = (torch.ones(1, 2, 3, 4), torch.ones(1, 2, 4, 5), torch.ones(1, 2, 5, 4),
              torch.ones(1, 1, 3, 5, dtype=torch.bool))
    source = torch.export.export(Scores(), (*inputs, -1))
    assert list(attention_products(source.graph).values()) == ["qk", "pv"]
    assert not attention_products(torch.export.export(Scores(), (*inputs, -2)).graph)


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
