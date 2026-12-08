"""Integer tensor kernels and the held-out model phases observed by the compiler."""

from spec import FP32_FORMAT, Unresolved, application
from spec.dsl.intent.workloads import (
    CapturedWorkload, GeneratedInputs, ModelEvaluation, OutputEvaluation, Phase, Tensor, attention, matrix_product,
)
from .nums import Accumulator, Operand


output_error = OutputEvaluation(
    Unresolved("maximum_absolute_error", "Supply an allowed absolute error at the workload output.")
)
inputs = GeneratedInputs(seed=1)
revision = Unresolved("model_revision", "Pin the held-out checkpoint and revision.")
dataset = Unresolved("application_dataset", "Freeze the split, samples and preprocessing.")


def model(name, *phases, quality, dependencies=()):
    capture = CapturedWorkload.from_phases(name, "qualification", "model2mlir", *phases, dependencies=dependencies)
    return ModelEvaluation(capture, revision, dataset, quality)


# Image classification
resnet50 = model(
    "resnet50",
    Phase("model", 1, (Tensor("image", "f32", (1, 3, 224, 224)),), (Tensor("logits", "f32", (1, 1000)),)),
    quality={
        "kind": "logits", "outputs": [{"program": "model", "output": 0}], "topk": [1, 5],
        "admission": [{"metric": "top1_agree", "aggregate": "mean", "min": 0.9375},
                      {"metric": "cosine", "aggregate": "mean", "min": 0.99}],
        "reporting": {"labels": {"field": "imagenet_label", "namespace": "ImageNet_1k",
                                 "path": "inputs/resnet50/{split}.json"}},
    },
)

# Autoregressive decoding
kv = Tensor("kv_cache", "f32", (2, 22, 1, 4, 64, 64))
positions = Tensor("positions", "i64", (22,))
decoder_output = (Tensor("last_logits", "f32", (1, 32000)), kv, positions)
tiny_llama = model(
    "tiny_llama",
    Phase("prefill", 1, (Tensor("tokens", "i64", (1, 32)),), decoder_output),
    Phase("decode", 32, (Tensor("next_token", "i64", (1, 1)), kv, positions), decoder_output),
    dependencies=(("prefill", "decode", "KV and position"), ("decode", "decode", "KV and position")),
    quality={
        "kind": "next_token_distribution",
        "outputs": [{"program": phase, "output": 0} for phase in ("prefill", "decode")],
        "admission": [{"metric": "kl_mean", "aggregate": "mean", "max": 0.075},
                      {"metric": "top1_agree", "aggregate": "mean", "min": 0.9}],
        "reporting": {"perplexity": {"exclude_final_decode_logit": True, "padding": "none",
                                     "score_tokens": "decode_steps", "targets": "teacher_forced_continuation",
                                     "threshold": "report_only"}},
    },
)

# Action prediction
mask = Tensor("prefix_mask", "i1", (1, 113))
prefix = Tensor("prefix_cache", "f32", (2, 16, 1, 113, 5, 64))
actions = Tensor("actions", "f32", (1, 50, 32))
time = Tensor("time", "f32", (1,))
prefix_inputs = (Tensor("image", "f32", (1, 3, 512, 512)), Tensor("image_mask", "i1", (1,)),
                 Tensor("language_tokens", "i64", (1, 48)), Tensor("language_mask", "i1", (1, 48)),
                 Tensor("state", "f32", (1, 32)))
error_limit = {"metric": "rel_rmse_worst", "max_ratio_to_baseline": 2.0}
smolvla = model(
    "smolvla",
    Phase("prefix_encode", 1, prefix_inputs, (mask, prefix)),
    Phase("flow_denoise", 10, (mask, prefix, actions, time), (actions, prefix, time)),
    Phase("action_decode", 1, (actions,), (actions,)),
    dependencies=(("prefix_encode", "flow_denoise", "prefix state"),
                  ("flow_denoise", "flow_denoise", "carried actions"),
                  ("flow_denoise", "action_decode", "final actions")),
    quality={
        "kind": "per_channel", "channels": {"first": 0, "last": 5}, "channel_axis": -1,
        "outputs": [{"program": "action_decode", "output": 0}],
        "admission": [dict(error_limit, aggregate="mean"), dict(error_limit, aggregate="p90"),
                      dict(error_limit, aggregate="max", report_only=True)],
        "reference": {"baseline": "native", "precision": "float32", "seeds": {"count": 4, "input": "noise"}},
    },
)


@application
class GemminiApplication:
    # Y[i,j] = sum_k A[i,k] * B[k,j]
    matmul = matrix_product(m=64, n=64, k=128, inputs=Operand, result=Accumulator,
                            generator=inputs, evaluation=output_error)
    # P = row_softmax(Q @ K.T / sqrt(head_dim)), Y = P @ V
    attention = attention(queries=32, keys=64, head_dim=64, inputs=Operand, scores=Accumulator,
                          result=FP32_FORMAT.dtype, generator=inputs, evaluation=output_error)
    models = (resnet50, tiny_llama, smolvla)
    performance = {
        "latency": Unresolved("latency", "Supply a latency budget and units."),
        "throughput": Unresolved("throughput", "Supply a required output rate and units."),
        "energy": Unresolved("energy", "Supply an energy budget per completed workload."),
    }
