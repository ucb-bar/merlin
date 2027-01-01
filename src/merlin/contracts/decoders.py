"""Application probes for grouped-query attention and routed, clipped SwiGLU."""

from collections.abc import Sequence
from dataclasses import KW_ONLY, asdict, dataclass, fields, replace
from math import exp, fsum, isfinite

from .applications import Matmul, RotaryScaling
from .numerics.blocks import BlockScale, PackedFormat
from .numerics.scaled import ScaledDot
from .views import Record


def _quality(metric: object, reason: object) -> None:
    if not all(isinstance(item, str) and item.strip() for item in (metric, reason)):
        raise ValueError("expected a metric and an explicit unresolved bound")


@dataclass(frozen=True, kw_only=True)
class DecoderStudy:
    """Decoder assignments and numerical comparison criteria for a routed model."""

    attention: PackedFormat
    cache: PackedFormat
    router: PackedFormat
    experts: tuple[PackedFormat, ...]
    weight_shift: tuple[PackedFormat, int]
    quality_metric: str
    missing_bound: str

    def record(self, dot: ScaledDot) -> Record:
        shifted, shift = self.weight_shift
        if shifted not in self.experts or any(
            f not in dot.formats for f in (self.attention, self.cache, self.router, *self.experts)
        ):
            raise ValueError("decoder study refers to an undeclared format or expert")
        _quality(self.quality_metric, self.missing_bound)
        output = dot.accumulator.name.removesuffix(".raw").upper()
        return {
            "attention_format": self.attention.name,
            "kv_cache_format": self.cache.name,
            "moe_router_format": self.router.name,
            "moe_expert_formats": [f.name for f in self.experts],
            f"moe_{shifted.name}_weight_scale": asdict(replace(dot.scale, exponent_shift=shift)),
            "kernel_comparison": f"exact {output} bits against the selected independent kernel golden",
            "screening": ["relative_frobenius_error", "cosine_similarity"],
            "quality_metric": self.quality_metric,
            "quality_bound": {"unresolved": self.missing_bound},
        }


_ROLES = ("attention_format", "kv_cache_format", "moe_router_format")
_STUDY = {*_ROLES, "moe_expert_formats", "kernel_comparison", "screening", "quality_metric", "quality_bound"}


def decoder_evaluation(application: Record, policy: Record) -> Record:
    """Read the application study, including old exports that stored it with the arithmetic."""
    if "evaluation" in application:
        study = application["evaluation"]
        if isinstance(study, dict) and study.keys() & policy.keys():
            raise ValueError("decoder evaluation declared twice")
    elif _STUDY <= policy.keys():
        study = {k: v for k, v in policy.items() if k in _STUDY or (k.startswith("moe_") and k.endswith("_weight_scale"))}
    else:
        return {}

    if not isinstance(study, dict) or not _STUDY <= study.keys():
        raise ValueError("incomplete decoder evaluation")
    bound = study["quality_bound"]
    _quality(study["quality_metric"], bound.get("unresolved") if isinstance(bound, dict) else None)
    experts = study["moe_expert_formats"]
    formats = [fmt["name"] for fmt in policy.get("projection_formats", ())]
    if not isinstance(experts, list) or any(name not in formats for name in experts + [study[k] for k in _ROLES]):
        raise ValueError("decoder evaluation refers to an undeclared format")
    scales = study.keys() - _STUDY
    if len(scales) != 1 or not scales <= {f"moe_{name}_weight_scale" for name in experts}:
        raise ValueError("expected a weight scale for one declared expert format")
    scale = study[scales.pop()]
    if not isinstance(scale, dict) or scale.keys() != {field.name for field in fields(BlockScale)}:
        raise ValueError("expected a block scale for the expert weights")
    base = policy.get("operand_scale", {})
    if type(scale["exponent_shift"]) is not int or any(
        scale[k] != base.get(k) for k in scale if k != "exponent_shift"
    ):
        raise ValueError("expert scale can change only the operand exponent shift")
    return study


def _positive(*sizes: int) -> None:
    if any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("expected positive integer dimensions")


@dataclass(frozen=True)
class Context:
    tokens: int
    past: int
    head_size: int

    def __post_init__(self) -> None:
        _positive(self.tokens, self.head_size)
        if type(self.past) is not int or self.past < 0:
            raise ValueError("expected a nonnegative cache length")


@dataclass(frozen=True)
class DecoderLayer:
    """One pre-norm block with a shared head width for queries, keys and values."""

    name: str
    _: KW_ONLY
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    norm_epsilon: float
    rope_theta: int
    context: Context
    qkv_bias: bool = False
    rotary_scaling: RotaryScaling | None = None

    def __post_init__(self) -> None:
        _positive(self.hidden, self.intermediate, self.heads, self.kv_heads, self.rope_theta)
        if self.hidden != self.heads * self.context.head_size or self.heads % self.kv_heads:
            raise ValueError("expected whole query groups and a head layout covering the hidden width")
        if not self.name or not isfinite(self.norm_epsilon) or self.norm_epsilon <= 0:
            raise ValueError("expected a named decoder and positive finite normalization epsilon")

    def kv_head(self, query_head: int) -> int:
        if type(query_head) is not int or not 0 <= query_head < self.heads:
            raise ValueError("query head outside the layer")
        return query_head // (self.heads // self.kv_heads)

    def projection(self, name: str, *, mapping: str, seed: int) -> Matmul:
        """Shape of one FP32 reference projection before bias and activation."""
        kv_width = self.kv_heads * self.context.head_size
        widths = {
            "query": (self.hidden, self.hidden), "key": (self.hidden, kv_width),
            "value": (self.hidden, kv_width), "output": (self.hidden, self.hidden),
            "gate": (self.hidden, self.intermediate), "up": (self.hidden, self.intermediate),
            "down": (self.intermediate, self.hidden),
        }
        k, n = widths[name]
        return Matmul(f"{name}_projection", self.context.tokens, k, n, seed, input_bound=None, mapping=mapping)

    def probe(self, *, metric: str, missing_bound: str) -> Record:
        layer = asdict(self)
        layer.update(layer.pop("context"))
        return {
            "id": self.name, "decoder": layer,
            "phases": ["rms_norm", "qkv_projection", "rope", "kv_cache_append", "causal_gqa",
                       "output_projection", "residual", "rms_norm", "gate_up_projection",
                       "swiglu", "down_projection", "residual"],
            "quality": {"metric": metric, "bound": {"unresolved": missing_bound}},
            "revision": {"unresolved": "Pin model checkpoint and revision."},
            "dataset": {"unresolved": "Pin corpus, preprocessing and token policy."},
        }


@dataclass(frozen=True)
class RoutedExperts:
    """Biased top-k with a stable tie order and a clipped, shifted SwiGLU."""

    name: str
    _: KW_ONLY
    hidden: int
    intermediate: int
    experts: int
    top_k: int
    norm_epsilon: float
    swiglu_alpha: float
    swiglu_clip: float

    def __post_init__(self) -> None:
        _positive(self.hidden, self.intermediate, self.experts, self.top_k)
        if self.top_k > self.experts:
            raise ValueError("top_k exceeds the expert count")
        if not self.name or not all(isfinite(x) and x > 0 for x in (
            self.norm_epsilon, self.swiglu_alpha, self.swiglu_clip
        )):
            raise ValueError("expected named experts and positive finite normalization and clipping parameters")

    def route(self, logits: Sequence[float]) -> tuple[tuple[int, float], ...]:
        if len(logits) != self.experts or not all(map(isfinite, logits)):
            raise ValueError("expected one finite logit per expert")
        indices = sorted(range(self.experts), key=lambda i: (-logits[i], i))[:self.top_k]
        weights = [exp(logits[i] - logits[indices[0]]) for i in indices]
        total = fsum(weights)
        return tuple((i, w / total) for i, w in zip(indices, weights, strict=True))

    def activate(self, gate: float, up: float) -> float:
        gate = min(gate, self.swiglu_clip)
        up = min(max(up, -self.swiglu_clip), self.swiglu_clip)
        scaled = exp(-abs(self.swiglu_alpha * gate))
        sigmoid = (1.0 if gate >= 0 else scaled) / (1.0 + scaled)
        return gate * sigmoid * (up + 1)

    def probe(self) -> Record:
        clip = self.swiglu_clip
        return {
            "id": self.name, "phases": ["router", "top_k", "expert_swiglu", "weighted_sum"],
            "expert": asdict(self),
            "routing": f"Top {self.top_k} biased logits; ties by expert index; normalize exponentials over selected experts.",
            "activation": f"Clamp gate above {clip:g} and up to [-{clip:g},{clip:g}]; "
                          f"gate * sigmoid({self.swiglu_alpha:g}*gate) * (up+1).",
        }
