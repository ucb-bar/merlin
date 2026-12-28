"""Decoder-layer workloads and mathematical projection kernels."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import exp, fsum, isfinite

from merlin.contracts.applications import Matmul as MatrixCase
from merlin.contracts.applications import Capture, RotaryScaling, device_errors, workloads
from merlin.contracts.numerics.blocks import PackedFormat
from merlin.contracts.numerics.scaled import DecoderStudy
from merlin.contracts.views import Application

from .config import MODEL


# region 1. Decoder layer inputs and projection shapes

@dataclass(frozen=True)
class GeneratedInputs:
    seed: int
    algorithm: str = "shake256-small-integers-v1"


@dataclass(frozen=True)
class Matmul:
    """FP32 C = A @ B with generated inputs."""
    m: int
    k: int
    n: int
    generator: GeneratedInputs
    dtype: str = "fp32.raw"


@dataclass(frozen=True)
class Attention:
    """FP32 causal attention over a cached prefix and the new query tokens."""
    queries: int
    keys: int
    head_dim: int
    cached_keys: int
    generator: GeneratedInputs
    dtype: str = "fp32.raw"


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
    rotary_scaling: RotaryScaling | None = None
    past: int = 2048
    tokens: int = 64
    head_size: int = 128

    def projection(self, name: str) -> Matmul:
        """FP32 reference for one projection before bias and activation."""
        kv_width = self.kv_heads * self.head_size
        widths = {"query": (self.hidden, self.hidden), "key": (self.hidden, kv_width),
                  "value": (self.hidden, kv_width), "output": (self.hidden, self.hidden),
                  "gate": (self.hidden, self.intermediate), "up": (self.hidden, self.intermediate),
                  "down": (self.intermediate, self.hidden)}
        k, n = widths[name]
        return Matmul(m=self.tokens, k=k, n=n, generator=GeneratedInputs(1))

    def kv_head(self, query_head: int) -> int:
        if not 0 <= query_head < self.heads:
            raise ValueError("query head outside the layer")
        return query_head // (self.heads // self.kv_heads)

    def attention_head(self) -> Attention:
        return Attention(queries=self.tokens, keys=self.past + self.tokens, head_dim=self.head_size,
                         cached_keys=self.past, generator=GeneratedInputs(1))


DECODERS = (
    # Frequency bands follow transformers v5.3.0, modeling_rope_utils.py.
    DecoderLayer(
        "llama31_8b", 4096, 14336, 32, 8, 1e-5, 500000,
        rotary_scaling=RotaryScaling(
            factor=8, original_context=8192, low_frequency_factor=1, high_frequency_factor=4,
        ),
    ),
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

    def route(self, logits: Sequence[float]) -> tuple[tuple[int, float], ...]:
        """Select experts for one token from the router output after bias."""
        if len(logits) != self.experts or not all(map(isfinite, logits)):
            raise ValueError("expected one finite logit per expert")
        indices = sorted(range(self.experts), key=lambda i: (-logits[i], i))[:self.top_k]
        maximum = logits[indices[0]]
        weights = [exp(logits[i] - maximum) for i in indices]
        total = fsum(weights)
        return tuple((i, w / total) for i, w in zip(indices, weights))

    def activate(self, gate: float, up: float) -> float:
        """High-precision biased gate/up activation before the down projection."""
        gate = min(gate, self.swiglu_clip)
        up = min(max(up, -self.swiglu_clip), self.swiglu_clip)
        scaled = exp(self.swiglu_alpha * gate)
        return gate * (scaled / (1.0 + scaled)) * (up + 1)


class DecoderApplications:
    decoder_layers = DECODERS
    phases = ("rms_norm", "qkv_projection", "rope", "kv_cache_append", "causal_gqa",
              "output_projection", "residual", "rms_norm", "gate_up_projection",
              "swiglu", "down_projection", "residual")
    mixture_of_experts = ExpertLayer()

    def __init__(self, decoder: DecoderLayer) -> None:
        self.selected_decoder = decoder
        self.query_projection = decoder.projection("query")
        self.key_projection = decoder.projection("key")
        self.value_projection = decoder.projection("value")
        self.output_projection = decoder.projection("output")
        self.gate_projection = decoder.projection("gate")
        self.up_projection = decoder.projection("up")
        self.down_projection = decoder.projection("down")
        self.causal_attention = decoder.attention_head()


@lru_cache
def application_spec(model: str = "tiny") -> DecoderApplications:
    for decoder in DECODERS:
        if decoder.name == model:
            return DecoderApplications(decoder)
    raise ValueError(f"unknown decoder layer {model!r}")


Applications = application_spec(MODEL)

# endregion

# region 3. Compiler-visible workloads

QUALITY_METRIC = "token-weighted perplexity ratio against the same reference evaluation"
MISSING_BOUND = "Supply checkpoint, corpus, token policy and perplexity-ratio acceptance bound."


def decoder_study(dense: PackedFormat, compact: PackedFormat) -> DecoderStudy:
    return DecoderStudy(
        attention=dense, cache=dense, router=dense, experts=(dense, compact),
        weight_shift=(compact, 2), quality_metric=QUALITY_METRIC, missing_bound=MISSING_BOUND,
    )


def application(applications: DecoderApplications = Applications, quality_metric: str = QUALITY_METRIC) -> Application:
    query = applications.query_projection
    expert = applications.mixture_of_experts
    decoders = [{
        "id": layer.name, "phases": list(applications.phases), "decoder": asdict(layer),
        "quality": {"metric": quality_metric, "bound": {"unresolved": MISSING_BOUND}},
        "revision": {"unresolved": "Pin model checkpoint and revision."},
        "dataset": {"unresolved": "Pin corpus, preprocessing and token policy."},
    } for layer in applications.decoder_layers]
    matrix = MatrixCase("query_projection", m=query.m, k=query.k, n=query.n,
                        mapping="projection", seed=query.generator.seed, input_bound=None)
    routing = dict(
        id=expert.name,
        phases=["router", "top_k", "expert_swiglu", "weighted_sum"],
        expert=asdict(expert),
        routing="Top four biased logits; ties by expert index; normalize exponentials over selected experts.",
        activation="Clamp gate above 7 and up to [-7,7]; gate * sigmoid(1.702*gate) * (up+1).",
    )
    return workloads(
        "mx_gemmini",
        matmuls=(matrix,),
        probes=(*decoders, routing, Capture.resnet50(), Capture.tiny_llama(), Capture.smolvla()),
        acceptance=dict(kind="unresolved", scope="Exact BF16 kernel bits require the selected independent golden. "
                        "Whole-model perplexity acceptance remains unbound.",
                        device_errors=device_errors(
                            dict.fromkeys(("projection", "add", "subtract", "multiply", "maximum", "exp", "reciprocal",
                                           "rsqrt"), 2.0**-4),
                            scope="FP8 matrix products with a BF16 result and every block scale at one, and BF16 lanes.")),
        unresolved=(
            "FP32 mathematical workload definitions do not establish equivalence to the MX quantized implementation.",
            "No native FP4/FP6/FP8 numerical test is generated without an independently checked MX arithmetic evaluator.",
        ),
    )
