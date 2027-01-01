"""Projection shapes, grouped-query decoders and routed expert captures."""

from dataclasses import replace

from merlin.contracts.applications import (
    Capture,
    RotaryScaling,
    device_errors,
    pending_accuracy,
    workloads,
)
from merlin.contracts.decoders import Context, DecoderLayer, RoutedExperts
from merlin.contracts.numerics.blocks import PackedFormat
from merlin.contracts.numerics.scaled import DecoderStudy
from merlin.contracts.views import Application

from .config import MODEL

WINDOW = Context(tokens=64, past=2048, head_size=128)
DECODERS = (
    # Frequency bands follow transformers v5.3.0, modeling_rope_utils.py.
    DecoderLayer(
        "llama31_8b", hidden=4096, intermediate=14336, heads=32, kv_heads=8,
        norm_epsilon=1e-5, rope_theta=500000, context=WINDOW,
        rotary_scaling=RotaryScaling(
            factor=8, original_context=8192, low_frequency_factor=1, high_frequency_factor=4,
        ),
    ),
    DecoderLayer("llama2_7b", hidden=4096, intermediate=11008, heads=32, kv_heads=32,
                 norm_epsilon=1e-5, rope_theta=10000, context=WINDOW),
    DecoderLayer("llama2_13b", hidden=5120, intermediate=13824, heads=40, kv_heads=40,
                 norm_epsilon=1e-5, rope_theta=10000, context=WINDOW),
    DecoderLayer("qwen25_7b", hidden=3584, intermediate=18944, heads=28, kv_heads=4,
                 norm_epsilon=1e-6, rope_theta=1000000, context=WINDOW, qkv_bias=True),
    DecoderLayer("mistral_7b", hidden=4096, intermediate=14336, heads=32, kv_heads=8,
                 norm_epsilon=1e-5, rope_theta=10000, context=WINDOW),
    DecoderLayer("tiny", hidden=512, intermediate=1536, heads=4, kv_heads=2,
                 norm_epsilon=1e-6, rope_theta=10000, context=replace(WINDOW, past=256), qkv_bias=True),
)

EXPERTS = RoutedExperts(
    "gpt_oss_20b", hidden=2880, intermediate=2880, experts=32, top_k=4,
    norm_epsilon=1e-5, swiglu_alpha=1.702, swiglu_clip=7.0,
)

QUALITY_METRIC = "token-weighted perplexity ratio against the same reference evaluation"
MISSING_BOUND = "Supply checkpoint, corpus, token policy and perplexity-ratio acceptance bound."


def decoder_study(dense: PackedFormat, compact: PackedFormat) -> DecoderStudy:
    return DecoderStudy(
        attention=dense, cache=dense, router=dense, experts=(dense, compact),
        weight_shift=(compact, 2), quality_metric=QUALITY_METRIC, missing_bound=MISSING_BOUND,
    )


def application() -> Application:
    selected = {layer.name: layer for layer in DECODERS}[MODEL]
    query = selected.projection("query", mapping="projection", seed=1)
    layers = tuple(layer.probe(metric=QUALITY_METRIC, missing_bound=MISSING_BOUND) for layer in DECODERS)
    return workloads(
        "mx_gemmini",
        matmuls=(query,),
        probes=(*layers, EXPERTS.probe(), *Capture.standard()),
        acceptance=pending_accuracy(
            "Exact BF16 kernel bits require the selected independent golden. "
            "Whole-model perplexity acceptance remains unbound."
        ) | {"device_errors": device_errors(
            dict.fromkeys(("projection", "vpu_scalar", "exp", "reciprocal", "rsqrt"), 2.0**-4),
            scope="FP8 matrix products with a BF16 result and every block scale at one, and BF16 lanes.")},
        unresolved=(
            "FP32 mathematical workload definitions do not establish equivalence to the MX quantized implementation.",
            "No native FP4/FP6/FP8 numerical test is generated without an independently checked MX arithmetic evaluator.",
        ),
    )
