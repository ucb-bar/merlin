"""Seeded PyTorch programs and independent checks for declared application shapes."""

import math
import struct

import torch


def rotary_frequencies(decoder):
    inverse = decoder["rope_theta"] ** (-torch.arange(0, decoder["head_size"], 2) / decoder["head_size"])
    config = decoder["rotary_scaling"]
    if config is None:
        return inverse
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
        if (cfg := decoder["rotary_scaling"]) is not None:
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
    """Exact signed integer logits with a floating softmax and value product."""

    def __init__(self, scale=None):
        super().__init__()
        self.scale = scale
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, query, key, value):
        product = torch.ops.aten._int_mm.default(query, key.transpose(-1, -2))
        scale = query.shape[-1] ** -0.5 if self.scale is None else self.scale
        return self.softmax(product.float() * scale) @ value.float()


class GroupedSignedAttention(torch.nn.Module):
    """Reuse each transposed key and value across the queries in its group."""

    def __init__(self, scale, groups, fanout):
        super().__init__()
        self.scale, self.groups, self.fanout = scale, groups, fanout
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, *args):
        keys = tuple(key.transpose(-1, -2) for key in args[:self.groups])
        values = args[self.groups:2 * self.groups]
        queries = args[2 * self.groups:]
        dot = torch.ops.aten._int_mm.default
        scores = tuple(dot(query, keys[i // self.fanout]) for i, query in enumerate(queries))
        return tuple(
            self.softmax(score.float() * self.scale) @ values[i // self.fanout].float()
            for i, score in enumerate(scores)
        )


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
