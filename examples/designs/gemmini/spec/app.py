"""Gemmini workloads, observable outputs and numerical acceptance criteria."""

from merlin.contracts.applications import (
    Calibration,
    Dataset,
    Matmul,
    Metric,
    Model,
    Phase,
    Tensor,
    attention,
    quality,
    workloads,
)

from .config import TARGET
from .nums import ACCUMULATOR_BITS, OPERAND_BITS

# Frozen evaluation inputs. Paths are relative to this source revision.
DATASET = Dataset(
    source="merlin-full-model@e7df771e8d21a51d4a21a6eeaa50c1baa17a0006",
    inputs="examples/gemmini/numerics/MANIFEST.json",
    manifest_sha256="aa913c17afdc885a6c51648f2e298ede60f41bd599b883e6fd6630270da91b95",
    selection="examples/gemmini/numerics/sources.yaml",
)


def resnet50():
    """Classify one image and measure agreement on the logits."""
    image = Tensor("image", "f32", (1, 3, 224, 224))
    logits = Tensor("logits", "f32", (1, 1000))
    labels = dict(field="imagenet_label", namespace="ImageNet_1k", path="inputs/resnet50/{split}.json")
    return Model(
        "resnet50",
        revision="IMAGENET1K_V2",
        capture="resnet50_v1_5",
        phases=(Phase("model", inputs=(image,), outputs=(logits,), capture="forward"),),
        calibration=Calibration(count=1024),
        quality=quality(
            "logits", outputs=(("model", 0),), topk=[1, 5],
            admission=(Metric("top1_agree", min=0.9375), Metric("cosine", min=0.99)),
            reporting=dict(labels=labels),
        ),
    )


def tiny_llama():
    """Prefill once, then pass the cache and positions through 32 decode steps."""
    tokens = Tensor("tokens", "i64", (1, 32))
    token = Tensor("next_token", "i64", (1, 1))
    logits = Tensor("last_logits", "f32", (1, 32000))
    kv = Tensor("kv_cache", "f32", (2, 22, 1, 4, 64, 64))
    positions = Tensor("positions", "i64", (22,))
    outputs = (logits, kv, positions)
    perplexity = dict(
        score_tokens="decode_steps", targets="teacher_forced_continuation",
        exclude_final_decode_logit=True, padding="none", threshold="report_only",
    )
    return Model(
        "tiny_llama",
        revision="fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        phases=(
            Phase("prefill", inputs=(tokens,), outputs=outputs),
            Phase("decode", inputs=(token, kv, positions), outputs=outputs, invocations=32),
        ),
        dependencies=(
            ("prefill", "decode", "KV and position"),
            ("decode", "decode", "KV and position"),
        ),
        calibration=Calibration(
            count=1024, planes=(("softmax_output", 2), ("softmax_partner", 2)),
            min_cosine=0.947588, max_relative_rmse=0.457351,
        ),
        quality=quality(
            "next_token_distribution", outputs=(("prefill", 0), ("decode", 0)),
            admission=(Metric("kl_mean", max=0.075), Metric("top1_agree", min=0.9)),
            reporting=dict(perplexity=perplexity),
        ),
    )


def smolvla():
    """Encode the prefix, denoise actions ten times and score channels 0 through 5."""
    inputs = (
        Tensor("image", "f32", (1, 3, 512, 512)),
        Tensor("image_mask", "i1", (1,)),
        Tensor("language_tokens", "i64", (1, 48)),
        Tensor("language_mask", "i1", (1, 48)),
        Tensor("state", "f32", (1, 32)),
    )
    mask = Tensor("prefix_mask", "i1", (1, 113))
    prefix = Tensor("prefix_cache", "f32", (2, 16, 1, 113, 5, 64))
    actions = Tensor("actions", "f32", (1, 50, 32))
    time = Tensor("time", "f32", (1,))

    def error(aggregate, *, report_only=False):
        return Metric("rel_rmse_worst", aggregate, max_ratio_to_baseline=2.0, report_only=report_only)

    return Model(
        "smolvla",
        revision="c83c3163b8ca9b7e67c509fffd9121e66cb96205",
        phases=(
            Phase("prefix_encode", inputs=inputs, outputs=(mask, prefix)),
            Phase("flow_denoise", inputs=(mask, prefix, actions, time), outputs=(actions, prefix, time), invocations=10),
            Phase("action_decode", inputs=(actions,), outputs=(actions,)),
        ),
        dependencies=(
            ("prefix_encode", "flow_denoise", "prefix state"),
            ("flow_denoise", "flow_denoise", "carried actions"),
            ("flow_denoise", "action_decode", "final actions"),
        ),
        calibration=Calibration(
            count=100, planes=(("softmax_output", 2), ("residual_operand", 2)),
            min_cosine=0.999165, max_relative_rmse=0.057791,
        ),
        quality=quality(
            "per_channel", outputs=(("action_decode", 0),), channels=dict(first=0, last=5), channel_axis=-1,
            admission=(error("mean"), error("p90"), error("max", report_only=True)),
            reference=dict(baseline="native", precision="float32", seeds=dict(count=4, input="noise")),
        ),
    )


def application():
    """Bounded matrix products must match exactly. Attention still needs a tolerance."""
    products = (
        Matmul("three_panels", m=16, k=48, n=16, seed=1, input_bound=3),
        Matmul("partial_tiles", m=17, k=33, n=19, seed=2, input_bound=3),
        Matmul("declared_workload", m=64, k=128, n=64, seed=1, input_bound=3,
               generator="shake256-small-integers-v1"),
    )
    probe = attention(
        queries=32, keys=64, head_dim=64, seed=1,
        operand=("sint", OPERAND_BITS), score=("sint", ACCUMULATOR_BITS), result="fp32.raw",
        maximum_absolute_error="Supply an allowed absolute error at the workload output.",
    )
    return workloads(
        TARGET, dataset=DATASET, models=(resnet50(), tiny_llama(), smolvla()),
        matmuls=products, probes=(probe,),
        acceptance=dict(kind="exact_integer", scope="raw-i32 matrix products with bounded integer operands"),
        unresolved=(("Availability of frozen evaluation payloads and whole-model execution remain "
                    "separate from these matrix test cases."),),
    )
