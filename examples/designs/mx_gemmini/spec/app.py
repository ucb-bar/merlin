"""Projection shapes, grouped-query decoders and routed expert captures."""

from dataclasses import replace

from merlin.contracts.applications import (
    Capture,
    RotaryScaling,
    pending_accuracy,
    workloads,
)
from merlin.contracts.decoders import Context, DecoderLayer, DecoderStudy, RoutedExperts
from merlin.contracts.views import Application

from .config import IMAGE
from .nums import FP4_QUAD, FP8_SINGLE, dot

WINDOW = Context(tokens=64, past=2048, head_size=128)
TINY = DecoderLayer(
    "tiny", hidden=512, intermediate=1536, heads=4, kv_heads=2,
    norm_epsilon=1e-6, rope_theta=10000, context=replace(WINDOW, past=256), qkv_bias=True,
)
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
    TINY,
)

EXPERTS = RoutedExperts(
    "gpt_oss_20b", hidden=2880, intermediate=2880, experts=32, top_k=4,
    norm_epsilon=1e-5, swiglu_alpha=1.702, swiglu_clip=7.0,
)

STUDY = DecoderStudy(
    attention=FP8_SINGLE, cache=FP8_SINGLE, router=FP8_SINGLE,
    experts=(FP8_SINGLE, FP4_QUAD), weight_shift=(FP4_QUAD, 2),
    quality_metric="token-weighted perplexity ratio against the same reference evaluation",
    missing_bound="Supply checkpoint, corpus, token policy and perplexity-ratio acceptance bound.",
)


def application() -> Application:
    query = TINY.projection("query", mapping="projection", seed=1)
    layers = tuple(
        layer.probe(metric=STUDY.quality_metric, missing_bound=STUDY.missing_bound) for layer in DECODERS
    )
    return workloads(
        IMAGE.namespace,
        evaluation=STUDY.record(dot),
        matmuls=(query,),
        probes=(*layers, EXPERTS.probe(), *Capture.standard()),
        acceptance=pending_accuracy(
            "Exact BF16 kernel bits require the selected independent golden. "
            "Whole-model perplexity acceptance remains unbound."
        ),
        unresolved=(
            "FP32 mathematical workload definitions do not establish equivalence to the MX quantized implementation.",
            "No native FP4/FP6/FP8 numerical test is generated without an independently checked MX arithmetic evaluator.",
        ),
    )
