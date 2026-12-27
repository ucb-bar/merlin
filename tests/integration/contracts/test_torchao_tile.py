import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest

from merlin.contracts import load_design, write_design
from merlin.oot.repository.manifest import ENCODED_ISA, IFACE
from merlin.oot.repository.scaffold import create
from merlin.oot.repository.scheme_contracts import contract_digest

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
ATLAS = DESIGNS / "atlas/spec"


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
    with pytest.raises(ValueError, match="expected logical CPU FP32 operand"):
        rewrite(torch.export.export(Product(), narrow), adapter.quantizer())

    lhs = torch.zeros(32, 32)
    boundary = adapter.profile["flush_below"]
    lhs[0, :4] = torch.tensor([boundary / 2, -boundary / 2, boundary, 448.0])
    packed, _ = adapter.encode(lhs, lhs)
    assert packed[0, :4].view(torch.uint8).tolist() == [0, 128, 8, 119]
    lhs[0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="requires finite inputs"):
        adapter.encode(lhs, lhs)


def _frontend(tmp_path, target):
    initial = tmp_path / "starter"
    files = create(initial, target=target, design=DESIGNS / target / "spec",
                   flavor="xdsl", levels=["tile", "isa"], input=IFACE, output=ENCODED_ISA)
    assert initial / "frontend/torchao_quantizer.py" in files
    return initial.rename(tmp_path / "relocated")


def test_generated_quantizer_pins_design_and_admission(tmp_path):
    oot = _frontend(tmp_path, "atlas")
    hook = run_path(str(oot / "frontend/torchao_quantizer.py"))
    profile = hook["profile"]
    with pytest.raises(ValueError, match="unknown design mapping"):
        profile("absent")
    with pytest.raises(ValueError, match="numerical spec"):
        profile("mxu0_matmul", scale=0.5)
    with pytest.raises(ValueError, match="does not declare"):
        profile("mxu1_matmul", recipe="undeclared")
    with pytest.raises(ValueError, match="does not declare"):
        profile("mxu1_matmul", weight_optimizer="undeclared")
    selected = profile("mxu1_matmul", recipe="tile_dynamic")["recipe"]["quantization"]
    m, n, _ = load_design(ATLAS).software["mappings"]["mxu1_matmul"]["tile"]
    assert (selected["activation_rows"], selected["weight_rows"]) == (m, n)
    schemes = oot / "global-opt/quantization/schemes.json"
    selected = profile("mxu0_matmul")
    original = schemes.read_text()
    for policy in (selected["recipe"], selected["cast"]):
        restricted = json.loads(original)
        del restricted["contracts"][contract_digest(policy)]
        schemes.write_text(json.dumps(restricted))
        with pytest.raises(ValueError, match="does not match a numerical contract"):
            hook["quantizer"]("mxu0_matmul")
    schemes.write_text(original)

    design = load_design(ATLAS)
    design.application["matmuls"][0]["seed"] += 1
    changed = write_design(design, tmp_path / "changed")
    (oot / "frontend/spec/app.py").write_bytes((changed / "app.py").read_bytes())
    with pytest.raises(ValueError, match="differs from the prepared design"):
        profile("mxu0_matmul")
    recipes = design.numerics["quantization"]["anchored_dot"]["recipes"]
    recipes["tile_vpu"]["probability"] = -7
    design.validate()
    recipes["tile_vpu"]["softmax"] = "unknown"
    with pytest.raises(ValueError, match="unsupported softmax contract"):
        design.validate()
    recipes["tile_vpu"]["softmax"] = "bf16_tree32_q12"
    recipes["tile_static"]["probability"] = True
    with pytest.raises(ValueError, match="invalid probability scale"):
        design.validate()


@pytest.fixture
def scaled(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    hook = run_path(str(_frontend(tmp_path, "atlas") / "frontend/torchao_quantizer.py"))

    def apply(source, **options):
        return rewrite(source, hook["quantizer"]("mxu1_matmul", **options))

    return torch, apply


def test_scaled_tail_keeps_one_grid_over_k_and_live_activation_rows(tmp_path, scaled):
    torch, apply = scaled

    class Product(torch.nn.Module):
        def forward(self, x, w):
            return x @ w

    x, w = torch.ones(33, 33), torch.zeros(33, 33)
    w[0, :32], w[-1, -1] = 1., .25
    source = torch.export.export(Product(), (x, w))
    live = x.clone()
    live[-1, :] *= 1024
    for recipe in ("tile_static", "tile_dynamic"):
        graph, (site,) = apply(source, calibration_inputs=(x, w), recipe=recipe)
        assert site["weight_exponents"] == (-8, -10)
        path = tmp_path / f"{recipe}.pt2"
        torch.export.save(torch.export.export(graph, (x, w)), path)
        run = torch.export.load(path).module()
        expected = live @ w
        if recipe == "tile_static":
            expected[-1] = 1.75 * (x @ w)[-1]
        assert torch.equal(run(live, w), expected.bfloat16())
        assert not run(x * 0, w).any()
        with pytest.raises(RuntimeError, match="finite BF16"):
            run(x * float("nan"), w)


def test_scaled_sites_keep_distinct_calibration_and_pinned_weights(scaled):
    torch, apply = scaled

    class Projections(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(4, 4)
            self.b = torch.nn.Linear(4, 4)

        def forward(self, x, scale):
            return self.a(x), self.b(x * scale)

    x = torch.eye(4).reshape(1, 4, 4)
    # A denoising timestep may be a single broadcast value with stride zero.
    scale = torch.tensor(8.).expand(1)
    model = Projections().eval()
    with torch.no_grad():
        model.a.weight.fill_(.123)
        model.b.weight.fill_(.236)
    source = torch.export.export(model, (x, scale))
    saved = {name: t.clone() for name, t in source.state_dict.items()}
    with pytest.raises(ValueError, match="requires calibration"):
        apply(source, calibration_samples=[])
    # Finite activations can still overflow the covariance used by GPTQ.
    with pytest.raises(ValueError, match="finite symmetric Gram"):
        apply(source, calibration_samples=[(1e20 * x, scale)], weight_optimizer="gptq")
    graph, sites = apply(source, calibration_samples=[(x, scale), (2 * x, scale)],
                         recipe="tile_static", weight_optimizer="gptq")
    assert [s["activation_exponent"] for s in sites] == [-7, -4]
    assert all(torch.equal(saved[name], t) for name, t in source.state_dict.items())
    assert all(s["weight_sha256"] != s["source_weight_sha256"] for s in sites)
    assert all(y.shape == x.shape and y.isfinite().all() for y in graph(x, scale))


def test_awq_folds_only_when_every_use_can_be_compensated(scaled):
    torch, apply = scaled

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(4, 4)
            self.a = torch.nn.Linear(4, 4)
            self.b = torch.nn.Linear(4, 4)
            self.gain = torch.nn.Parameter(torch.ones(4))

        def forward(self, x):
            h = self.gain * x if self.mode.startswith("gain") else self.up(x)
            if self.mode == "square":
                h = h * h
            z = h.to(x.dtype) if self.mode.startswith("gain") else h
            y = self.a(z) + self.b(z)
            return y + h if self.mode.endswith("residual") else y

    model = Block().eval()
    x = torch.arange(16).float().reshape(4, 4)
    for mode in ("fold", "residual", "square", "gain", "gain_residual", "tied"):
        model.mode = mode
        if mode == "tied":
            model.b.weight = model.a.weight
            with pytest.raises(ValueError, match="unshared"):
                apply(torch.export.export(model, (x,)), calibration_samples=[(x,)], weight_optimizer="awq")
            continue
        graph, sites = apply(torch.export.export(model, (x,)), calibration_samples=[(x,)], weight_optimizer="awq")
        folds = [s["awq"] for s in sites if "awq" in s]
        if mode in ("fold", "gain"):
            assert len(folds) == 2 and folds[0] == folds[1]
            dense = Block().eval()
            dense.mode = mode
            dense.load_state_dict(graph.state_dict(), strict=False)
            torch.testing.assert_close(dense(x), model(x))
        else:
            assert not folds


def test_optimized_gated_projection_matches_bringup_recipes(scaled):
    torch, apply = scaled

    class Gated(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(3, 4, bias=False)
            self.up = torch.nn.Linear(3, 4, bias=False)
            self.down = torch.nn.Linear(4, 2, bias=False)

        def forward(self, x):
            return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

    model = Gated().eval()
    with torch.no_grad():
        for i, weight in enumerate(model.parameters()):
            ramp = torch.arange(weight.numel()).reshape_as(weight)
            weight.copy_(((7 * ramp + 5 * i) % 17 - 8) / 13)
    x = torch.tensor([[2., -1., .125], [-3., .5, -.75], [1., 3., .25], [.5, 1., -.5]])
    source = torch.export.export(model, (x,))
    # BF16 words from atlas-torchao eea3faee, reference_hw IPT (ref_cpu).
    # Calibrate on x, then double the input to distinguish the live scale.
    expected = {
        "tile_static": [[49029, 16012], [48863, 16038], [16000, 16121], [48762, 16131]],
        "tile_dynamic": [[49153, 16028], [16039, 48992], [48790, 16448], [48762, 16131]],
    }
    for recipe, words in expected.items():
        graph, sites = apply(source, calibration_samples=[(x,)], recipe=recipe, weight_optimizer="awq_gptq")
        assert sites[-1]["awq"]["alpha"] == .75
        assert graph(2 * x).bfloat16().view(torch.uint16).tolist() == words


def test_native_attention_replaces_only_the_connected_softmax(scaled):
    torch, apply = scaled

    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            scores = torch.where(mask, q @ k, torch.finfo(torch.float32).min)
            return scores.softmax(-1).to(v.dtype) @ v, v.softmax(-1)

    # A single nonzero value exposes the actual FP8 probability through PV.
    v = torch.zeros(33, 2)
    v[0, 0] = 1
    args = torch.zeros(1, 32), torch.ones(32, 33), v, (torch.arange(33) < 30)[None]
    exported = torch.export.export(Attention(), args)
    for recipe, roles, byte in (("tile_static", ["qk", "pv"], 0x51),
                                ("tile_vpu", ["qk", "softmax", "pv"], 0x50)):
        graph, sites = apply(exported, recipe=recipe, calibration_samples=[])
        assert [s["role"] for s in sites if s["status"] == "replaced"] == roles
        output, standalone = graph(*args)
        assert (output[0, 0] * 256).to(torch.float8_e4m3fn).view(torch.uint8).item() == byte
        assert torch.equal(standalone, v.softmax(-1))
    with pytest.raises(RuntimeError, match="bounded attention"):
        graph(torch.full_like(args[0], 2.), *args[1:])

    class Shared(torch.nn.Module):
        def forward(self, q, k, v):
            probabilities = (q @ k).softmax(-1)
            return probabilities @ v, probabilities

    shared = torch.export.export(Shared(), args[:3])
    graph, sites = apply(shared, recipe="tile_vpu", calibration_samples=[])
    assert [s["role"] for s in sites if s["status"] == "replaced"] == ["qk", "pv"]
    assert torch.equal(graph(*args[:3])[1], Shared()(*args[:3])[1])


def test_outline_live_linear_in_context(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.compiler.quantization.capture import export_tiles
    from merlin.testgen.quantization.authored import replay_outlined

    quantizer = run_path(str(_frontend(tmp_path, "atlas") / "frontend/torchao_quantizer.py"))["quantizer"]
    x = torch.ones(1, 33, 35)
    live = x.clone()
    live[:, -1] *= 4
    model = torch.nn.Linear(35, 34).eval()
    with torch.no_grad():
        model.weight.fill_(.25)
        model.weight[-1] *= 2
        model.bias.fill_(.125)
    source = torch.export.export(model, (x,))
    for recipe in ("tensor", "tile_static", "tile_dynamic"):
        rule = quantizer("mxu1_matmul", calibration_samples=[(x,)], recipe=recipe)
        graph, _ = rewrite(source, rule)
        expected = [graph(v) for v in (x, live)]
        device, = rule.outline_linears(graph)
        assert not rule.outline_linears(graph)
        calls, programs = [], {}

        def execute(op, args, goldens, programs=programs, calls=calls):
            key = op.program_key()
            if key not in programs:
                programs[key] = export_tiles(op, args)
            calls.append(args)
            return programs[key][0].module()(*args)

        for v, output in zip((x, live), expected, strict=True):
            result, = replay_outlined(graph, (v,), [device], execute)
            assert torch.equal(result, output)
        with pytest.raises(ValueError, match="device readback differs"):
            replay_outlined(graph, (live,), [device], lambda op, args, goldens: (*goldens[:-1], -goldens[-1]))
        assert torch.equal(graph(x), expected[0])  # Failure must also remove the hook.
        # Two row panels and two output panels, each spanning two K steps.
        count = {"tensor": 1, "tile_static": 2, "tile_dynamic": 4}[recipe]
        assert len(calls[0]) == 8 + count
        assert torch.equal(calls[0][-1], calls[1][-1]) == (recipe != "tile_dynamic")
        (program, converted), = programs.values()
        assert "prov.softmax" not in converted.module.attributes
        panels = program.module()(*calls[1])
        assert len(panels) == 4
        assert panels[-1][0, 1].float() + model.bias[-1] == expected[1][0, -1, -1]
        # Two K tiles per operand. One BF16 output and one expanded column per window.
        minimum = 4 * 1024 + 2 * 2048
        with pytest.raises(ValueError, match="complete reduction"):
            list(device.windows(calls[1], minimum - 1))
        windows = list(device.windows(calls[1], minimum))
        assert len(windows) == 4
        for (piece, args), expected_panel in zip(windows, panels, strict=True):
            assert piece.source_sites == device.source_sites and len(args) == 5
            assert torch.equal(piece(*args)[0], expected_panel)
        # Charge the shared activation and any common scale once per pair.
        budget = 6 * 1024 + (3 if recipe == "tensor" else 4) * 2048
        pairs = list(device.windows(calls[1], budget))
        assert [len(op.chains) for op, _ in pairs] == [2, 2]
        assert all(torch.equal(x, y) for (op, args), ref in zip(pairs, (panels[:2], panels[2:]), strict=True)
                   for x, y in zip(op(*args), ref, strict=True))
        (whole, _), = device.windows(calls[1], 32 * 1024)
        assert whole is device


def test_sibling_projections_share_only_the_live_activation(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.testgen.quantization.authored import replay_outlined

    class Projections(torch.nn.Module):
        def __init__(self, separated=False):
            super().__init__()
            self.separated = separated
            self.a = torch.nn.Linear(35, 64, bias=False)
            self.b = torch.nn.Linear(35, 32, bias=False)
            self.c = torch.nn.Linear(35, 32, bias=False)
            self.tail = torch.nn.Linear(35, 31, bias=False)

        def forward(self, x, y):
            a = self.a(x).view(33, 2, 32)
            if self.separated:
                a = a.relu()
            b = self.b(x)
            return a, b, self.c(y), self.tail(y)

    quantizer = run_path(str(_frontend(tmp_path, "atlas") / "frontend/torchao_quantizer.py"))["quantizer"]
    model = Projections().eval()
    with torch.no_grad():
        model.b.weight.mul_(8)
    x = torch.randn(33, 35, generator=torch.Generator().manual_seed(7))
    args = x, x.clone()
    source = torch.export.export(model, args)
    for recipe in ("tile_static", "tile_dynamic"):
        rule = quantizer("mxu1_matmul", calibration_samples=[args], recipe=recipe)
        graph, sites = rewrite(source, rule)
        changed = x * .25, x * 2
        expected = graph(*changed)
        # Two row tiles, three column tiles and the respective scale columns.
        capacity = 5 * 32 * 64 + (6 + (3 if recipe == "tile_static" else 6)) * 2048
        devices = rule.outline_linears(graph, group_bytes=capacity)
        assert [len(device.chains) for device in devices] == [6, 2, 2]
        assert devices[0].source_sites == tuple(s["site"] for s in sites[:2])
        seen = []

        def execute(op, inputs, outputs, seen=seen):
            seen.append(len(inputs))
            return op(*inputs)

        values = replay_outlined(graph, changed, devices, execute)
        assert all(torch.equal(a, b) for a, b in zip(values, expected, strict=True))
        assert seen[0] == (13 if recipe == "tile_static" else 16)
        graph, _ = rewrite(source, rule)
        assert len(rule.outline_linears(graph, group_bytes=capacity - 1)) == 4
        graph, _ = rewrite(torch.export.export(Projections(separated=True).eval(), args), rule)
        assert len(rule.outline_linears(graph, group_bytes=capacity)) == 4
        graph, _ = rewrite(source, rule)
        first = next(n for n in graph.graph.nodes if n.op == "call_module")
        first.kwargs = {"scales": (-1, (0, 0))}
        with pytest.raises(ValueError, match="linear scales differ"):
            rule.outline_linears(graph, group_bytes=capacity)


def test_outline_live_attention_in_context(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.compiler.quantization.capture import export_tiles

    quantizer = run_path(str(_frontend(tmp_path, "atlas") / "frontend/torchao_quantizer.py"))["quantizer"]

    class Attention(torch.nn.Module):
        def __init__(self, scale=.125, share=False):
            super().__init__()
            self.scale, self.share = scale, share

        def forward(self, q, k, v, mask):
            scores = (q + .125) @ k
            scores *= self.scale
            masked = torch.where(mask, scores.to(q.dtype), torch.finfo(q.dtype).min)
            result = masked.softmax(-1).to(v.dtype) @ v
            return result + 1., scores if self.share else v.softmax(-1)

    gen = torch.Generator().manual_seed(10)
    q, k, v = (torch.randn(1, 2, *shape, generator=gen) for shape in ((3, 64), (64, 33), (33, 7)))
    mask = torch.arange(33).expand(1, 1, 3, 33) < 30
    inputs = q, k, v, mask

    def prepare(model, recipe="tile_vpu"):
        rule = quantizer("mxu1_matmul", calibration_samples=[], recipe=recipe)
        graph, _ = rewrite(torch.export.export(model, inputs), rule)
        return rule, graph

    rule, graph = prepare(Attention())
    changed = .5 * q, k, -2 * v, mask.roll(2, -1)
    expected = [graph(*args) for args in (inputs, changed)]
    head, = rule.outline_attention(graph)
    calls = []
    hook = head.register_forward_pre_hook(lambda module, args: calls.append(args))
    for args, pair in zip((inputs, changed), expected, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(graph(*args), pair, strict=True))
    hook.remove()
    assert len(calls) == 4 and not torch.equal(calls[0][-1], calls[2][-1])
    assert not torch.equal(expected[0][0], expected[1][0])
    program, converted = export_tiles(head, calls[0])
    assert converted.module.attributes["prov.softmax"].data == "bf16_tree32_q12"
    assert torch.equal(head.unpack(program.module()(*calls[2])).float() + 1., expected[1][0][0, 0])
    with pytest.raises(RuntimeError, match="one visible key"):
        graph(q, k, v, torch.zeros_like(mask))
    with pytest.raises(RuntimeError, match="scale factors"):
        graph(q * 65536, k * 65536, v, mask)

    for model, recipe in ((Attention(share=True), "tile_vpu"), (Attention(.2), "tile_vpu"),
                          (Attention(), "tile_static")):
        rule, graph = prepare(model, recipe)
        before = graph.code
        assert not rule.outline_attention(graph)
        assert graph.code == before


def test_additive_mask_requires_a_proven_zero_or_hidden_key(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    quantizer = run_path(str(_frontend(tmp_path, "atlas") / "frontend/torchao_quantizer.py"))["quantizer"]
    rule = quantizer("mxu1_matmul", calibration_samples=[], recipe="tile_vpu")

    class Attention(torch.nn.Module):
        def __init__(self, hidden, alpha=1):
            super().__init__()
            self.hidden, self.alpha = hidden, alpha

        def forward(self, q, k, v, valid):
            mask = torch.where(valid, torch.zeros(()), torch.full((), self.hidden))
            scores = torch.add((q @ k) * .5, mask.unsqueeze(0).unsqueeze(0), alpha=self.alpha)
            return scores.softmax(-1) @ v

    gen = torch.Generator().manual_seed(71)
    q, k, v = (torch.randn(1, 2, *shape, generator=gen) for shape in ((1, 4), (4, 5), (5, 4)))
    valid = torch.tensor([[True, False, True, True, False]])
    args = q, k, v, valid
    for sentinel in (-torch.inf, torch.finfo(q.dtype).min):
        graph, _ = rewrite(torch.export.export(Attention(sentinel), args), rule)
        expected = graph(*args), graph(q, k, v, ~valid)
        assert len(rule.outline_attention(graph)) == 1
        assert torch.equal(graph(*args), expected[0])
        assert torch.equal(graph(q, k, v, ~valid), expected[1])
        with pytest.raises(RuntimeError, match="one visible key"):
            graph(q, k, v, torch.zeros_like(valid))

    for model in (Attention(-1.), Attention(-torch.inf, 0)):
        graph, _ = rewrite(torch.export.export(model, args), rule)
        assert not rule.outline_attention(graph)


def test_boolean_sdpa_requires_the_same_rows_and_a_zero_empty_result(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    quantizer = run_path(str(_frontend(tmp_path, "atlas") / "frontend/torchao_quantizer.py"))["quantizer"]
    rule = quantizer("mxu1_matmul", calibration_samples=[], recipe="tile_vpu")

    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    gen = torch.Generator().manual_seed(109)
    q, k, v = (torch.randn(1, 2, n, 4, generator=gen) for n in (2, 5, 5))
    mask = torch.tensor([[True, False, True, True, False], [False] * 5])
    args = q, k, v, mask
    source = torch.export.export(Attention(), args)
    graph, _ = rewrite(source, rule)
    expected = graph(*args), graph(q, k, v, ~mask)
    assert not expected[0][:, :, 1].any()
    assert len(rule.outline_attention(graph)) == 1
    assert torch.equal(graph(*args), expected[0])
    assert torch.equal(graph(q, k, v, ~mask), expected[1])

    aten = torch.ops.aten
    for target, value in ((aten.where.ScalarSelf, 1.), (aten.amax.default, [-2]), (aten.eq.Scalar, 0.)):
        graph, _ = rewrite(source, rule)
        guard = next(node for node in graph.graph.nodes if node.target == target)
        guard.update_arg(1, value)
        assert not rule.outline_attention(graph)


def test_grouping_requires_explicit_key_value_repetition_and_a_shared_mask(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    rewrite = pytest.importorskip("m2m.quantize.authored").rewrite
    from merlin.compiler.quantization.capture import export_tiles

    quantizer = run_path(str(_frontend(tmp_path, "atlas") / "frontend/torchao_quantizer.py"))["quantizer"]
    rule = quantizer("mxu1_matmul", calibration_samples=[], recipe="tile_vpu")

    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            def expand(x):
                if x.shape[2] == 4:
                    return x
                return x.unsqueeze(3).expand(-1, -1, -1, 2, -1).reshape(1, 33, 4, 4)

            keys = expand(k).to(q.dtype).transpose(1, 2).transpose(2, 3)
            scores = (q @ keys) * .5
            probs = torch.where(mask, scores, -torch.inf).softmax(-1)
            return probs @ expand(v).permute(0, 2, 1, 3)

    gen = torch.Generator().manual_seed(10)
    q = torch.randn(1, 4, 2, 4, generator=gen)
    q[:, 1] *= .125
    k, v = (torch.randn(1, 33, 2, 4, generator=gen) for _ in range(2))
    mask = torch.arange(33).expand(1, 1, 2, 33) < 32
    inputs = q, k, v, mask
    graph, sites = rewrite(torch.export.export(Attention(), inputs), rule)
    changed = q * .5, k, v * 2, mask.roll(1, -1)
    expected = [graph(*args) for args in (inputs, changed)]
    device, = rule.outline_attention(graph, group=True)
    assert device.source_sites == tuple(s["site"] for s in sites)
    grouped_key = device.program_key()
    calls = []
    hook = device.register_forward_pre_hook(lambda op, args: calls.append(args))
    for args, output in zip((inputs, changed), expected, strict=True):
        assert torch.equal(graph(*args), output)
    hook.remove()
    assert device.count == 2 and len(calls) == 4
    assert not torch.equal(calls[0][-3], calls[0][-2])  # Keep the two query exponents.
    program, _ = export_tiles(device, calls[0])
    assert torch.equal(device.unpack(program.module()(*calls[2])).float(), expected[1][0, :2])
    # Identical values are insufficient. A copied V or a per-head mask must stay independent.
    for args in ((q, k, v.repeat_interleave(2, dim=2), mask), (q, k, v, mask.expand(-1, 4, -1, -1).clone())):
        graph, _ = rewrite(torch.export.export(Attention(), args), rule)
        head, = rule.outline_attention(graph, group=True)
        assert head.count == 1
        assert head.program_key() != grouped_key


def test_scaled_attention_keeps_mask_and_per_head_domains(scaled):
    torch, apply = scaled

    class Attention(torch.nn.Module):
        def forward(self, q, k, v, mask):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    q = torch.ones(1, 2, 2, 3)
    v = q.clone()
    v[:, 1] *= 65536
    mask = torch.tensor([[True, False], [False, False]])
    args = q, q.clone(), v, mask
    source = torch.export.export(Attention(), args)
    for recipe, roles in (("tile_static", ["qk", "pv"]), ("tile_vpu", ["qk", "softmax", "pv"])):
        graph, sites = apply(source, recipe=recipe, calibration_samples=[])
        assert [s["role"] for s in sites] == roles
        assert sites[-1]["quantization"]["probability"] == -8
        assert torch.equal(graph(*args), Attention()(*args))

    class BroadcastKey(torch.nn.Module):
        def forward(self, q, k, v):
            return (q @ k.transpose(-2, -1)).softmax(-1) @ v

    # The PV operands alone are compatible. Do not convert half a pair.
    source = torch.export.export(BroadcastKey(), (q, q[:, :1].clone(), v))
    with pytest.raises(ValueError, match="expanded batch and head"):
        apply(source, recipe="tile_dynamic", calibration_samples=[])


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_generated_rule_through_virtual_interface(tmp_path, mapping):
    pytest.importorskip("m2m.quantize.authored")
    oot = _frontend(tmp_path, "atlas")
    if mapping == "mxu1_matmul":
        with pytest.raises(ValueError, match="calibration operand pair"):
            run_path(str(oot / "frontend/torchao_quantizer.py"))["quantizer"](mapping)
    # model2MLIR binds a contract to one eager implementation per process.
    # The experiment's independent raw-tile oracle runs in a separate process.
    script = Path(__file__).with_name("check_torchao.py")
    subprocess.run([sys.executable, str(script), str(oot), mapping, str(tmp_path / "capture")], check=True)


def test_generated_gemmini_rule_uses_pt2e(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    pytest.importorskip("m2m.quantize.pt2e")
    oot = _frontend(tmp_path, "gemmini")
    hook = run_path(str(oot / "frontend/torchao_quantizer.py"))
    model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU()).eval()
    options = {"calibration_count": 4, "quant_format": "W4A4"}
    assert hook["profile"]("matmul", **options)["activation"]["quant_max"] == 7
    quantizer = hook["quantizer"]("matmul", model=model, **options)
    graph = torch.export.export(model, (torch.ones(16, 16),)).module()
    quantizer.validate(quantizer.annotate(graph))
    annotated = [node.target for node in graph.graph.nodes if "quantization_annotation" in node.meta]
    assert annotated == [torch.ops.aten.linear.default]
