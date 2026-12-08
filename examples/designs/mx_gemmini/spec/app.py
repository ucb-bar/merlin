"""Decoder-layer workloads and mathematical projection kernels."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp, fsum, isfinite

from spec import FP32_FORMAT, application
from spec.dsl.intent.workloads import GeneratedInputs, attention, matrix_product

# region 1. Decoder layer inputs and projection shapes

@dataclass(frozen=True)
class DecoderLayer:
    name: str
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    norm_epsilon: float
    rope_theta: int
    qkv_bias: bool = False
    llama3_rope: bool = False
    past: int = 2048
    tokens: int = 64
    head_size: int = 128

    def projection(self, name):
        """FP32 reference for one projection before bias and activation."""
        kv_width = self.kv_heads * self.head_size
        widths = {"query": (self.hidden, self.hidden), "key": (self.hidden, kv_width),
                  "value": (self.hidden, kv_width), "output": (self.hidden, self.hidden),
                  "gate": (self.hidden, self.intermediate), "up": (self.hidden, self.intermediate),
                  "down": (self.intermediate, self.hidden)}
        k, n = widths[name]
        return matrix_product(m=self.tokens, k=k, n=n, inputs=FP32_FORMAT.dtype,
                              result=FP32_FORMAT.dtype, generator=GeneratedInputs(1))

    def kv_head(self, query_head):
        if not 0 <= query_head < self.heads:
            raise ValueError("query head outside the layer")
        return query_head // (self.heads // self.kv_heads)

    def attention_head(self):
        dtype = FP32_FORMAT.dtype
        return attention(queries=self.tokens, keys=self.past + self.tokens, head_dim=self.head_size,
                         inputs=dtype, scores=dtype, result=dtype, cached_keys=self.past,
                         generator=GeneratedInputs(1))


DECODERS = (
    DecoderLayer("llama31_8b", 4096, 14336, 32, 8, 1e-5, 500000, llama3_rope=True),
    DecoderLayer("llama2_7b", 4096, 11008, 32, 32, 1e-5, 10000),
    DecoderLayer("llama2_13b", 5120, 13824, 40, 40, 1e-5, 10000),
    DecoderLayer("qwen25_7b", 3584, 18944, 28, 4, 1e-6, 1000000, qkv_bias=True),
    DecoderLayer("mistral_7b", 4096, 14336, 32, 8, 1e-5, 10000),
    DecoderLayer("tiny", 512, 1536, 4, 2, 1e-6, 10000, qkv_bias=True, past=256),
)

# endregion

# region 2. Routed experts and application outputs

@dataclass(frozen=True)
class ExpertLayer:
    name: str = "gpt_oss_20b"
    hidden: int = 2880
    intermediate: int = 2880
    experts: int = 32
    top_k: int = 4
    norm_epsilon: float = 1e-5
    swiglu_alpha: float = 1.702
    swiglu_clip: float = 7.0

    def route(self, logits):
        """Select experts for one token from the router output after bias."""
        if len(logits) != self.experts or not all(map(isfinite, logits)):
            raise ValueError("expected one finite logit per expert")
        indices = sorted(range(self.experts), key=lambda i: (-logits[i], i))[:self.top_k]
        maximum = logits[indices[0]]
        weights = [exp(logits[i] - maximum) for i in indices]
        total = fsum(weights)
        return tuple((i, w / total) for i, w in zip(indices, weights))

    def activate(self, gate, up):
        """High-precision biased gate/up activation before the down projection."""
        gate = min(gate, self.swiglu_clip)
        up = min(max(up, -self.swiglu_clip), self.swiglu_clip)
        scaled = exp(self.swiglu_alpha * gate)
        return gate * (scaled / (1.0 + scaled)) * (up + 1)


@lru_cache
def application_spec(model="tiny"):
    decoder = next((layer for layer in DECODERS if layer.name == model), None)
    if decoder is None:
        raise ValueError(f"unknown decoder layer {model!r}")

    @application
    class DecoderApplications:
        decoder_layers = DECODERS
        selected_decoder = decoder
        phases = ("rms_norm", "qkv_projection", "rope", "kv_cache_append", "causal_gqa",
                  "output_projection", "residual", "rms_norm", "gate_up_projection",
                  "swiglu", "down_projection", "residual")
        query_projection = decoder.projection("query")
        key_projection = decoder.projection("key")
        value_projection = decoder.projection("value")
        output_projection = decoder.projection("output")
        gate_projection = decoder.projection("gate")
        up_projection = decoder.projection("up")
        down_projection = decoder.projection("down")
        causal_attention = decoder.attention_head()
        mixture_of_experts = ExpertLayer()

    return DecoderApplications


Applications = application_spec()

# endregion
