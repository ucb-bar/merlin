"""Gemmini kernel workloads and requirements at the application output boundary."""

from spec import Unresolved, application
from spec.intent.workloads import (
    GeneratedInputs, ModelEvaluation, Workload, attention, matrix_product,
)

from .nums import OUTPUT_QUALITY, Accumulator, FP32_FORMAT, Operand


# region 1. Mathematical kernels

INPUTS = GeneratedInputs(seed=1)

MATMUL = matrix_product(
    m=64, n=64, k=128, inputs=Operand, result=Accumulator,
    generator=INPUTS, evaluation=OUTPUT_QUALITY,
)
ATTENTION = attention(
    queries=32, keys=64, head_dim=64, inputs=Operand, scores=Accumulator, result=FP32_FORMAT.dtype,
    generator=INPUTS, evaluation=OUTPUT_QUALITY,
)


# endregion

# region 2. Model evaluation

MODEL_REVISION = Unresolved("model_revision", "Pin the held-out checkpoint and revision.")
DATASET = Unresolved("application_dataset", "Freeze the evaluation split, samples and preprocessing.")
PERFORMANCE = {
    "latency": Unresolved("latency", "Supply a workload latency budget and units."),
    "throughput": Unresolved("throughput", "Supply a required output rate and units."),
    "energy": Unresolved("energy", "Supply an energy budget per completed workload."),
}

MODELS = (
    Workload("resnet50", "qualification", "model2mlir", ("model",)),
    Workload("tiny_llama", "qualification", "model2mlir", ("prefill", "decode"),
             (("prefill", "decode", "KV and position"), ("decode", "decode", "KV and position"))),
    Workload("smolvla", "qualification", "model2mlir", ("prefix_encode", "flow_denoise", "action_decode"),
             (("prefix_encode", "flow_denoise", "prefix state"),
              ("flow_denoise", "flow_denoise", "carried actions"),
              ("flow_denoise", "action_decode", "final actions"))),
)

MODEL_QUALITY = {
    "resnet50": {
        "admission": [
            {"aggregate": "mean", "metric": "top1_agree", "min": 0.9375},
            {"aggregate": "mean", "metric": "cosine", "min": 0.99},
        ],
        "kind": "logits",
        "outputs": [{"output": 0, "program": "model"}],
        "reporting": {
            "labels": {
                "field": "imagenet_label",
                "namespace": "ImageNet_1k",
                "path": "inputs/resnet50/{split}.json",
            }
        },
        "topk": [1, 5],
    },
    "smolvla": {
        "admission": [
            {
                "aggregate": "mean",
                "max_ratio_to_baseline": 2.0,
                "metric": "rel_rmse_worst",
            },
            {
                "aggregate": "p90",
                "max_ratio_to_baseline": 2.0,
                "metric": "rel_rmse_worst",
            },
            {
                "aggregate": "max",
                "max_ratio_to_baseline": 2.0,
                "metric": "rel_rmse_worst",
                "report_only": True,
            },
        ],
        "channel_axis": -1,
        "channels": {"first": 0, "last": 5},
        "kind": "per_channel",
        "outputs": [{"output": 0, "program": "action_decode"}],
        "reference": {
            "baseline": "native",
            "precision": "float32",
            "seeds": {"count": 4, "input": "noise"},
        },
    },
    "tiny_llama": {
        "admission": [
            {"aggregate": "mean", "max": 0.075, "metric": "kl_mean"},
            {"aggregate": "mean", "metric": "top1_agree", "min": 0.9},
        ],
        "kind": "next_token_distribution",
        "outputs": [
            {"output": 0, "program": "prefill"},
            {"output": 0, "program": "decode"},
        ],
        "reporting": {
            "perplexity": {
                "exclude_final_decode_logit": True,
                "padding": "none",
                "score_tokens": "decode_steps",
                "targets": "teacher_forced_continuation",
                "threshold": "report_only",
            }
        },
    },
}

# endregion


@application
class GemminiApplication:
    matmul = MATMUL
    attention = ATTENTION
    models = tuple(ModelEvaluation(w, MODEL_REVISION, DATASET, MODEL_QUALITY[w.id]) for w in MODELS)
    performance = PERFORMANCE
