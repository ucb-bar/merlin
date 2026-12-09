"""Author PyTorch workloads whose tensor boundaries come from the application spec."""

import math
from functools import partial
import struct

import numpy as np
import torch

from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts.numerics.formats import mapping_formats
from merlin.testgen.quantization.floating import capture as capture_fp8
from merlin.testgen.workload.applications import export_application
from merlin.testgen.workload.pytorch_corpus import case_from_arrays, package_cases
from merlin.testgen.workload.contraction_tiles import export_tile_case, shared_rhs_inputs
from merlin.testgen.workload.tile_references import reference_source, register_tile

BF16 = frozenset({"bf16"})


LLAMA3_ROTARY = {
    "factor": 8.0, "original_context": 8192, "low_frequency_factor": 1.0, "high_frequency_factor": 4.0,
}


def rotary_frequencies(decoder):
    inverse = decoder["rope_theta"] ** (-torch.arange(0, decoder["head_size"], 2) / decoder["head_size"])
    if not decoder["llama3_rope"]:
        return inverse
    # Llama 3.1 extends the wavelengths with a linear transition between the two cutoffs.
    config = LLAMA3_ROTARY
    wavelength = 2 * math.pi / inverse
    smooth = (config["original_context"] / wavelength - config["low_frequency_factor"]) / (
        config["high_frequency_factor"] - config["low_frequency_factor"]
    )
    fraction = smooth.clamp(0, 1)
    return inverse * (fraction + (1 - fraction) / config["factor"])


def verify_decoder(workload, result):
    """Check both RoPE tensors with scalar frequency bands and direct complex rotation."""
    decoder = workload["decoder"]
    _, (query, key, _), (rotated_query, rotated_key), _, *_ = result
    width = decoder["head_size"]
    frequencies, bands = [], {"unchanged": 0, "interpolated": 0, "scaled": 0}
    for channel in range(0, width, 2):
        inv = 1 / (decoder["rope_theta"] ** (channel / width))
        band = "unchanged"
        if decoder["llama3_rope"]:
            cfg = LLAMA3_ROTARY
            cycles = cfg["original_context"] * inv / (2 * math.pi)
            low, high = cfg["low_frequency_factor"], cfg["high_frequency_factor"]
            if cycles <= low:
                inv /= cfg["factor"]
                band = "scaled"
            elif cycles < high:
                mix = (cycles - low) / (high - low)
                inv = mix * inv + (1 - mix) * inv / cfg["factor"]
                band = "interpolated"
        frequencies.append(inv)
        bands[band] += 1
    # The layer evaluates frequencies and phases in FP32. Bound the discrepancy from
    # the scalar real-valued formula explicitly because small angular errors accumulate
    # with position, then use those exact saved FP32 phases for the complex reference.
    predicted = torch.tensor(frequencies, dtype=torch.float64)
    observed = rotary_frequencies(decoder)
    torch.testing.assert_close(observed.double(), predicted, atol=1e-11, rtol=1e-6)
    positions = range(decoder["past"], decoder["past"] + decoder["tokens"])
    periods = observed.tolist()
    angles = torch.tensor([[struct.unpack("f", struct.pack("f", pos * frequency))[0] for frequency in periods]
                           for pos in positions], dtype=torch.float64)
    turn = torch.polar(torch.ones_like(angles), angles)
    for tensor, rotated in ((query, rotated_query), (key, rotated_key)):
        head_major = tensor.double().reshape(decoder["tokens"], -1, width).transpose(0, 1)
        real, imaginary = head_major.chunk(2, dim=-1)
        reference = torch.complex(real, imaginary) * turn
        expected = torch.cat((reference.real, reference.imag), dim=-1).float()
        torch.testing.assert_close(rotated, expected, atol=1e-6, rtol=1e-6)
    return {"checks": ["scalar_rope_frequency_bands", "complex_rotation_for_query_and_key"], "frequency_bands": bands}


def rms_norm(x, gain, epsilon):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon) * gain


class DotReluAdd(torch.nn.Module):
    """Return both users of the ReLU so an illegal one-result fusion remains observable."""

    def forward(self, activation, weight, residual):
        relu = (activation @ weight).relu()
        return relu + residual, relu


class ScaledDotProductAttention(torch.nn.Module):
    def forward(self, query, key, value):
        product = query.float() @ key.float().transpose(-1, -2)
        scores = product * query.shape[-1] ** -0.5
        return scores.softmax(dim=-1) @ value.float()


class SignedAttention(torch.nn.Module):
    def forward(self, query, key, value):
        product = torch.ops.aten._int_mm.default(query, key.transpose(-1, -2))
        scores = product.float() * query.shape[-1] ** -0.5
        return scores.softmax(dim=-1) @ value.float()


def attention_application(workload):
    shapes = [workload[f"{operand}_shape"] for operand in ("query", "key", "value")]
    rng = torch.Generator().manual_seed(workload["seed"])
    formats = workload["operand_dtype"], workload["operand_bits"], workload["score_dtype"], workload["score_bits"]
    if workload["result_dtype"] != "fp32.raw":
        raise ValueError("the attention witness requires an FP32 output")
    if formats == ("sint", 8, "sint", 32):
        inputs = tuple(torch.randint(-4, 5, shape, generator=rng, dtype=torch.int8) for shape in shapes)
        return SignedAttention(), inputs
    if formats == ("bf16.raw", 16, "fp32.raw", 32):
        inputs = tuple(torch.randn(shape, generator=rng).bfloat16() for shape in shapes)
        return ScaledDotProductAttention(), inputs
    raise ValueError(f"the attention witness does not implement {formats}")


class DecoderBlock(torch.nn.Module):
    """One declared decoder layer with every phase boundary returned for checking."""

    def __init__(self, decoder, generator):
        super().__init__()
        self.epsilon = decoder["norm_epsilon"]
        self.head_size = width = decoder["head_size"]
        self.heads, self.kv_heads = decoder["heads"], decoder["kv_heads"]
        self.past, self.tokens = decoder["past"], decoder["tokens"]
        hidden, intermediate = decoder["hidden"], decoder["intermediate"]
        kv = self.kv_heads * width
        # Fixed seeded data qualifies the equations on this domain. Model quality requires checkpoint weights.
        for name, shape in {"query": (hidden, hidden), "key": (hidden, kv), "value": (hidden, kv),
                            "output": (hidden, hidden), "gate": (hidden, intermediate),
                            "up": (hidden, intermediate), "down": (intermediate, hidden)}.items():
            weight = torch.randn(shape, generator=generator) / shape[0] ** 0.5
            self.register_buffer(name, weight)
        for name, size in (("q_bias", hidden), ("k_bias", kv), ("v_bias", kv)):
            bias = (torch.randn(size, generator=generator) / 32 if decoder["qkv_bias"]
                    else torch.zeros(size))
            self.register_buffer(name, bias)
        for name in ("input_gain", "mlp_gain"):
            self.register_buffer(name, 1 + torch.randn(hidden, generator=generator) / 32)
        positions = torch.arange(self.past, self.past + self.tokens)
        angles = positions[:, None] * rotary_frequencies(decoder)
        self.register_buffer("cosine", angles.cos())
        self.register_buffer("sine", angles.sin())
        self.register_buffer("causal", torch.arange(self.past + self.tokens)[None, :] <= positions[:, None])

    def rope(self, x):
        first, second = x.split(self.head_size // 2, dim=-1)
        return torch.cat((first * self.cosine - second * self.sine,
                          second * self.cosine + first * self.sine), dim=-1)

    def attend(self, q, k, v):
        groups = self.heads // self.kv_heads
        queries = q.reshape(self.kv_heads, groups * self.tokens, self.head_size)
        scores = torch.bmm(queries, k.transpose(-1, -2)) * self.head_size ** -0.5
        scores = scores.reshape(self.heads, self.tokens, -1)
        scores = torch.where(self.causal, scores, -float("inf"))
        probabilities = scores.softmax(dim=-1).reshape(self.kv_heads, groups * self.tokens, -1)
        return torch.bmm(probabilities, v).reshape(self.heads, self.tokens, self.head_size)

    def forward(self, x, prior_k, prior_v):
        norm = rms_norm(x, self.input_gain, self.epsilon)
        q = norm @ self.query + self.q_bias
        k = norm @ self.key + self.k_bias
        v = norm @ self.value + self.v_bias
        query = self.rope(q.reshape(self.tokens, self.heads, self.head_size).transpose(0, 1))
        keys = self.rope(k.reshape(self.tokens, self.kv_heads, self.head_size).transpose(0, 1))
        values = v.reshape(self.tokens, self.kv_heads, self.head_size).transpose(0, 1)
        cache_k = torch.cat((prior_k, keys), dim=1)
        cache_v = torch.cat((prior_v, values), dim=1)
        attended = self.attend(query, cache_k, cache_v)
        update = attended.transpose(0, 1).reshape(self.tokens, -1) @ self.output
        residual = x + update
        mlp = rms_norm(residual, self.mlp_gain, self.epsilon)
        gate, up = mlp @ self.gate, mlp @ self.up
        activated = torch.nn.functional.silu(gate) * up
        down = activated @ self.down
        return (
            norm, (q, k, v), (query, keys), (cache_k, cache_v), attended, update,
            residual, mlp, (gate, up), activated, down, residual + down,
        )


def decoder_application(workload, seed):
    """Instantiate the workload's logical layer on deterministic CPU tensors."""
    decoder = workload["decoder"]
    generator = torch.Generator().manual_seed(seed)
    model = DecoderBlock(decoder, generator)
    cache = (decoder["kv_heads"], decoder["past"], decoder["head_size"])
    inputs = tuple(torch.randn(shape, generator=generator)
                   for shape in ((decoder["tokens"], decoder["hidden"]), cache, cache))
    return model, inputs


class ExpertRouter(torch.nn.Module):
    """Rank finite logits by descending score and then by ascending expert ID."""

    def __init__(self, experts, top_k):
        super().__init__()
        ids = torch.arange(experts)
        self.register_buffer("expert_ids", ids)
        self.register_buffer("earlier", ids[:, None] < ids[None, :])
        self.register_buffer("slots", torch.arange(top_k))

    def forward(self, logits):
        other = logits.unsqueeze(-1)
        current = logits.unsqueeze(-2)
        greater = (other > current).to(torch.int64)
        tied_earlier = (other == current).to(torch.int64) * self.earlier.to(torch.int64)
        rank = (greater + tied_earlier).sum(dim=-2)
        selected = rank.unsqueeze(-2) == self.slots[:, None]
        expert_ids = (selected.to(torch.int64) * self.expert_ids).sum(dim=-1)
        selected_scores = torch.where(selected, logits.unsqueeze(-2), 0.0).sum(dim=-1)
        return selected, expert_ids, selected_scores.softmax(dim=-1)


class RoutedExperts(torch.nn.Module):
    """A full-width routed expert phase with separable seeded expert weights."""

    def __init__(self, expert, generator):
        super().__init__()
        hidden, intermediate, count = expert["hidden"], expert["intermediate"], expert["experts"]
        self.epsilon = expert["norm_epsilon"]
        self.alpha, self.clip = expert["swiglu_alpha"], expert["swiglu_clip"]
        self.router = ExpertRouter(count, expert["top_k"])
        self.register_buffer("gain", 1 + torch.randn(hidden, generator=generator) / 32)
        router_weights = torch.randn((hidden, count), generator=generator) / hidden ** 0.5
        router_bias = torch.randn(count, generator=generator) / 4
        # Put one exact tie across the last retained slot on the zero token.
        router_bias[:expert["top_k"] - 1] = 2
        router_bias[expert["top_k"] - 1 : expert["top_k"] + 1] = 1
        self.register_buffer("router_weights", router_weights)
        self.register_buffer("router_bias", router_bias)
        for name, k, n in (("gate", hidden, intermediate), ("up", hidden, intermediate),
                           ("down", intermediate, hidden)):
            self.register_buffer(name, torch.randn((k, n), generator=generator) / k ** 0.5)
            self.register_buffer(f"{name}_scale", 0.5 + torch.rand((count, 1), generator=generator))
            self.register_buffer(f"{name}_bias", torch.randn((count, n), generator=generator) * 2)

    def forward(self, x):
        norm = rms_norm(x, self.gain, self.epsilon)
        logits = norm @ self.router_weights + self.router_bias
        selected, expert_ids, weights = self.router(logits)
        selected = selected.float()
        gate = (norm @ self.gate).unsqueeze(1) * (selected @ self.gate_scale) + selected @ self.gate_bias
        up = (norm @ self.up).unsqueeze(1) * (selected @ self.up_scale) + selected @ self.up_bias
        limited_gate = gate.clamp(max=self.clip)
        limited_up = up.clamp(-self.clip, self.clip)
        activated = limited_gate * torch.sigmoid(self.alpha * limited_gate) * (limited_up + 1)
        down = (activated @ self.down) * (selected @ self.down_scale) + selected @ self.down_bias
        weighted = (down * weights.unsqueeze(-1)).sum(dim=1)
        return logits, (expert_ids, weights), (gate, up, activated), (down, weighted, x + weighted)


def expert_application(workload, seed):
    expert = workload["expert"]
    generator = torch.Generator().manual_seed(seed)
    model = RoutedExperts(expert, generator)
    # A zero token exercises routing ties, while nonzero tokens exercise different expert mixtures.
    activations = torch.cat((torch.zeros((1, expert["hidden"])),
                             torch.randn((expert["top_k"], expert["hidden"]), generator=generator)))
    return model, (activations,)


def verify_expert(workload, result):
    """Check routing and nonlinear phase boundaries against scalar equations."""
    logits, (expert_ids, weights), (gate, up, activated), (down, weighted, _) = result
    expert = workload["expert"]
    expected_ids, expected_weights = [], []
    for token in logits.tolist():
        ordered = sorted(range(expert["experts"]), key=lambda index: (-token[index], index))[:expert["top_k"]]
        raw = [math.exp(token[index] - token[ordered[0]]) for index in ordered]
        expected_ids.append(ordered)
        expected_weights.append([value / math.fsum(raw) for value in raw])
    torch.testing.assert_close(expert_ids, torch.tensor(expected_ids), atol=0, rtol=0)
    torch.testing.assert_close(weights, torch.tensor(expected_weights), atol=1e-7, rtol=1e-6)
    clip, alpha = expert["swiglu_clip"], expert["swiglu_alpha"]
    want = []
    for gate_value, up_value in zip(gate.flatten().tolist(), up.flatten().tolist(), strict=True):
        bounded_gate = min(gate_value, clip)
        bounded_up = min(max(up_value, -clip), clip)
        want.append(bounded_gate * (bounded_up + 1) / (1 + math.exp(-alpha * bounded_gate)))
    torch.testing.assert_close(activated, torch.tensor(want).reshape(activated.shape), atol=1e-5, rtol=1e-6)
    summed = (down.double() * weights.double().unsqueeze(-1)).sum(dim=1).float()
    torch.testing.assert_close(weighted, summed, atol=1e-5, rtol=1e-6)
    tied = sum(len(set(row)) != len(row) for row in logits.tolist())
    return {
        "tokens": logits.shape[0], "routed_experts_per_token": expert["top_k"],
        "tokens_with_exact_logit_ties": tied, "first_token_expert_ids": expected_ids[0],
        "gate_clipped_elements": int((gate > clip).sum()),
        "up_clipped_elements": int((up.abs() > clip).sum()),
        "checks": ["exact_expert_ids", "scalar_softmax", "scalar_clipped_swiglu", "fp64_weighted_sum"],
    }


def atlas_application(workload):
    """Resolve the declared Atlas program geometry and CPU argument types."""
    if workload["id"] == "dot_relu_add_fanout":
        phase, = workload["observed_phases"]
        inputs = phase["inputs"]
        if [row["name"] for row in inputs] != ["activation", "weight", "residual"]:
            raise ValueError("the fan-out witness requires activation, weight and residual inputs")
        if any(row["dtype"] != "bf16" for row in inputs):
            raise ValueError("the fan-out witness requires BF16 operands")
        shape = [row["shape"] for row in inputs]
        model, seed = DotReluAdd(), 1
    elif workload["id"] == "scaled_dot_product_attention":
        return attention_application(workload)
    else:
        return None
    generator = torch.Generator().manual_seed(seed)
    return model, tuple(torch.randn(dims, generator=generator).bfloat16() for dims in shape)


def atlas_cases(design, mapping, floating, out):
    """Use the independently checked FP8 quantizer and two distinct input tiles."""
    from atlas_mlir_native.tile_reference import ordered_fp8_tile

    with np.load(floating / "tensors.npz", allow_pickle=False) as arrays:
        lhs, rhs = (torch.from_numpy(arrays[key]).view(torch.float8_e4m3fn) for key in ("lhs_fp8", "rhs_fp8"))
        expected = arrays["result_bf16"]
    next_lhs = lhs.view(torch.int8).roll(1, 0).view(torch.float8_e4m3fn)
    next_expected = np.roll(expected, 1, axis=0)
    recipe = reference_recipe(design, mapping)
    reference = {"kind": "ordered_fp8_bf16", "unit": design.name}
    identity = register_tile(recipe, reference)
    inputs = (lhs, next_lhs, rhs)
    np.testing.assert_array_equal(ordered_fp8_tile(lhs, rhs).view(torch.uint16).numpy(), expected, strict=True)
    case = export_tile_case("shared_rhs", out, identity, inputs, [expected, next_expected],
                            calls=((0, 2), (1, 2)))
    return [case], recipe, reference


def mx_cases(design, application, out):
    """Derive one test window from the declared projection and current block policy."""
    from merlin.contracts.dialects.virtual import mx_fp8_tile_signature
    from mx_gemmini_support.merlin_operands import encode_fp8
    from mx_gemmini_support.tile_reference import mx_fp8_tile

    mapping = application["mapping"]
    signature = mx_fp8_tile_signature(design, mapping)
    m, n, k = signature.mnk
    if not (application["m"] >= 2 * m and application["n"] >= n and application["k"] >= k):
        raise ValueError("shared-RHS witness needs two complete row tiles and one scale block")
    generator = torch.Generator().manual_seed(application["seed"])
    lhs, next_lhs, rhs = (torch.randn(shape, generator=generator) for shape in ((m, k), (m, k), (k, n)))
    scale_policy = design.numerics["policy"]["operand_scale"]

    inputs = shared_rhs_inputs(encode_fp8(signature, scale_policy, panel, rhs) for panel in (lhs, next_lhs))
    recipe = reference_recipe(design, mapping)
    reference = {"kind": "mxq_mxfp8", "unit": design.name,
                 "lanes": signature.lane_precision, "output_shape": [m, n]}
    identity = register_tile(recipe, reference)
    run = mx_fp8_tile(signature.lane_precision)
    outputs = [run(a, inputs[2]).view(torch.uint16).numpy() for a in inputs[:2]]
    exported = export_tile_case("shared_rhs", out, identity, inputs, outputs, calls=((0, 2), (1, 2)))
    return [exported], recipe, reference


def gemmini(design, destination, *, matrix, workloads, mxq):
    applications = {}
    for workload in workloads:
        phase, = workload["phases"]
        applications[workload["id"]] = export_application(
            design, destination / "applications" / workload["id"], phase, *attention_application(workload),
        )
    return {"applications": applications}


def _atlas_applications(design, destination, workloads):
    applications = {}
    for workload in workloads:
        authored = atlas_application(workload)
        if authored is None:
            raise ValueError(f"no authored example for {workload['id']}")
        name, = workload["phases"]
        applications[workload["id"]] = export_application(
            design, destination / workload["id"], name, *authored, elements=BF16,
        )
    return applications


def atlas(design, destination, *, matrix, workloads, mxq):
    mapping = matrix["mapping"]
    folder = destination / "floating"
    floating = capture_fp8(design, mapping, folder)
    case = case_from_arrays(mapping, folder, "tensors.npz", ("lhs", "rhs"),
                        ("lhs_fp8", "rhs_fp8", "result_bf16"))
    packaged = package_cases(design, destination, [case], elements=frozenset({"bf16", "f8E4M3FN"}))
    native = destination / "native"
    cases, recipe, reference = atlas_cases(design, mapping, folder, native / "pytorch")
    bound = package_cases(design, native, cases, tile_recipe=recipe, cpu_reference=reference,
                          reference_source=reference_source(reference["kind"]))
    applications = _atlas_applications(design, destination / "applications", workloads)
    return packaged | {"mapping": mapping, "floating": floating, "native": bound, "applications": applications}


class LogicalProjection(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.matmul(lhs, rhs)


def mx_gemmini(design, destination, *, matrix, workloads, mxq):
    from mx_gemmini_support.mxquant_source import MXQuantSource, REVISION

    case = matrix
    mxq = MXQuantSource.read(mxq)
    shape = ((case["m"], case["k"]), (case["k"], case["n"]))
    generator = torch.Generator().manual_seed(case["seed"])
    arguments = tuple(torch.randint(-4, 5, dims, generator=generator).float() for dims in shape)
    model = LogicalProjection()
    expected = model(*arguments).numpy()
    # The inputs are small exactly representable integers. Check CPU GEMM against exact integer arithmetic.
    lhs, rhs = (arg.numpy().astype(np.int64) for arg in arguments)
    np.testing.assert_array_equal(expected, (lhs @ rhs).astype(np.float32), strict=True)
    folder = destination / "logical"
    folder.mkdir(parents=True)
    torch.export.save(torch.export.export(model, arguments), folder / "program.pt2")
    np.savez(folder / "tensors.npz", lhs=lhs.astype(np.float32), rhs=rhs.astype(np.float32), out=expected)
    packaged = package_cases(design, destination, [(case["name"], folder, arguments, [expected])])
    if any(row["interface"]["contractions"] for row in packaged["programs"]):
        raise ValueError("a logical MX application matmul was placed without a device numerical contract")
    adapter = mapping_formats(design, case["mapping"])["static_int8_adapter"]
    native = destination / "native"
    with mxq.activate(native / "upstream"):
        cases, recipe, reference = mx_cases(design, case, native / "pytorch")
        reference["upstream"] = {"revision": REVISION}
        bound = package_cases(design, native, cases, tile_recipe=recipe, cpu_reference=reference,
                              reference_source=reference_source(reference["kind"]))
    applications = _generate_mx_applications(design, destination / "applications", case["seed"], workloads)
    return packaged | {"mapping": case["mapping"], "native": bound, "int8_adapter": adapter,
                       "applications": applications}


def _generate_mx_applications(design, destination, seed, workloads):
    applications = {}
    for workload in workloads:
        name = workload["id"]
        folder = destination / name
        scope = {"precision": "fp32", "seed": seed, "qualification": "functional_cpu_and_interface"}
        if decoder := workload.get("decoder"):
            authored = decoder_application(workload, seed)
            scope.update(kind="seeded_decoder_layer", decoder=decoder, weights="seeded_dense",
                         rotary=LLAMA3_ROTARY if decoder["llama3_rope"] else {"factor": 1})
            if decoder["llama3_rope"]:
                scope["rotary_reference"] = (
                    "https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/modeling_rope_utils.py"
                )
            oracle = partial(verify_decoder, workload)
        elif expert := workload.get("expert"):
            authored = expert_application(workload, seed)
            scope.update(kind="seeded_expert_layer", expert=expert, tokens=authored[1][0].shape[0],
                         weights="seeded_shared_dense_basis_with_per_expert_scales_and_biases",
                         activation_reference="https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py",
                         unresolved_spec_bindings=["checkpoint", "quality_evaluation"])
            oracle = partial(verify_expert, workload)
        else:
            raise ValueError(f"no authored example for {workload['id']}")
        applications[name] = export_application(
            design, folder, "forward", *authored, phase_outputs=workload["phases"],
            functional_scope=scope, oracle=oracle,
        )
    return applications
