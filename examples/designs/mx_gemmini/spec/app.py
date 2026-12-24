"""Decoder-layer workloads and mathematical projection kernels."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import exp, fsum, isfinite

# The formats of the matrix products, and the decoder layer the examples run. An alternative is a format with patterns of
# layer names, as in ("mxfp4", ["*.mlp.*"]), and the first one that matches a layer applies. The hardware multiplies every
# format in config.py, so changing these changes programs, not the design. The default also names the tile of the examples,
# so it has to be one of the PROJECTIONS in nums.py. Plain mxfp6 is not, and can only be an alternative.
# "scales" is how software computes the block scales. A format that is not listed uses TorchAO's default, which spreads a
# block over the whole format. Merlin refuses that for FP8 and FP6, because the mesh cannot add such products. They follow
# the requantizer of the hardware, whose rule is in nums.py.
FORMATS = {"default": "mxfp8", "alternatives": [],
           "scales": {"mxfp8": "requantizer", "mxfp6": "requantizer", "mxfp6_lut": "requantizer"}}
MODEL = "tiny"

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
        return Matmul(m=self.tokens, k=k, n=n, generator=GeneratedInputs(1))

    def kv_head(self, query_head):
        if not 0 <= query_head < self.heads:
            raise ValueError("query head outside the layer")
        return query_head // (self.heads // self.kv_heads)

    def attention_head(self):
        return Attention(queries=self.tokens, keys=self.past + self.tokens, head_dim=self.head_size,
                         cached_keys=self.past, generator=GeneratedInputs(1))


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
def application_spec(model=MODEL):
    decoder = next((layer for layer in DECODERS if layer.name == model), None)
    if decoder is None:
        raise ValueError(f"unknown decoder layer {model!r}")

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

# region 3. Compiler-visible workloads

QUALITY_BOUND = {"unresolved": "Supply checkpoint, corpus, token policy and perplexity-ratio acceptance bound."}


def application(applications, quality_metric, *, projection, mapping, decoder_schedule):
    query = applications.query_projection
    expert = applications.mixture_of_experts
    decoders = [{
        "id": layer.name, "phases": list(applications.phases), "decoder": asdict(layer),
        "quality": {"metric": quality_metric, "bound": dict(QUALITY_BOUND)},
        "revision": {"unresolved": "Pin model checkpoint and revision."},
        "dataset": {"unresolved": "Pin corpus, preprocessing and token policy."},
    } for layer in applications.decoder_layers]
    selected = next(row for row in decoders if row["id"] == applications.selected_decoder.name)
    selected.update(projection_format=projection, schedule=decoder_schedule)
    return {
        "schema": "merlin.design.app", "target": "mx_gemmini", "formats": FORMATS,
        "matmuls": [{"name": "query_projection", "mapping": mapping, "m": query.m, "k": query.k,
                     "n": query.n, "input_bound": None, "seed": query.generator.seed}],
        "workloads": [*decoders, {
            "id": expert.name, "phases": ["router", "top_k", "expert_swiglu", "weighted_sum"],
            "expert": asdict(expert),
            "routing": "Top four biased logits; ties by expert index; normalize exponentials over selected experts.",
            "activation": "Clamp gate above 7 and up to [-7,7]; gate * sigmoid(1.702*gate) * (up+1).",
        }],
        "acceptance": {"kind": "unresolved",
                       "scope": "Exact BF16 kernel bits require the selected independent golden. Whole-model "
                                "perplexity acceptance remains unbound."},
        "unresolved": ["FP32 mathematical workload definitions do not establish equivalence to the MX quantized "
                       "implementation.",
                       "No native FP4/FP6/FP8 numerical test is generated without an independently checked MX "
                       "arithmetic evaluator."],
    }

# endregion
