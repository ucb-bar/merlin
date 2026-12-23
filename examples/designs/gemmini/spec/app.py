"""Integer tensor kernels and the held-out model phases observed by the compiler."""

from copy import deepcopy
from dataclasses import dataclass

from .nums import ACCUMULATOR_BITS, OPERAND_BITS

# The format of the matrix products. The mesh multiplies no other.
FORMATS = {"default": "int8"}


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class Phase:
    id: str
    invocations: int
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]


@dataclass(frozen=True)
class Model:
    id: str
    phases: tuple[Phase, ...]
    quality: dict
    dependencies: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class GeneratedInputs:
    seed: int
    algorithm: str = "shake256-small-integers-v1"


@dataclass(frozen=True)
class Matmul:
    m: int
    n: int
    k: int
    generator: GeneratedInputs
    input_names: tuple[str, str] = ("a", "b")


@dataclass(frozen=True)
class Attention:
    queries: int
    keys: int
    head_dim: int
    generator: GeneratedInputs
    maximum_absolute_error: float | str
    operand_dtype: str = "sint"
    operand_bits: int = OPERAND_BITS
    score_dtype: str = "sint"
    score_bits: int = ACCUMULATOR_BITS
    result_dtype: str = "fp32.raw"


inputs = GeneratedInputs(seed=1)


# Image classification
resnet50 = Model(
    "resnet50",
    (Phase("model", 1, (Tensor("image", "f32", (1, 3, 224, 224)),), (Tensor("logits", "f32", (1, 1000)),)),),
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
tiny_llama = Model(
    "tiny_llama",
    (
        Phase("prefill", 1, (Tensor("tokens", "i64", (1, 32)),), decoder_output),
        Phase("decode", 32, (Tensor("next_token", "i64", (1, 1)), kv, positions), decoder_output),
    ),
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
smolvla = Model(
    "smolvla",
    (
        Phase("prefix_encode", 1, prefix_inputs, (mask, prefix)),
        Phase("flow_denoise", 10, (mask, prefix, actions, time), (actions, prefix, time)),
        Phase("action_decode", 1, (actions,), (actions,)),
    ),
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


class GemminiApplication:
    # Y[i,j] = sum_k A[i,k] * B[k,j]
    matmul = Matmul(m=64, n=64, k=128, generator=inputs)
    # P = row_softmax(Q @ K.T / sqrt(head_dim)), Y = P @ V
    attention = Attention(
        queries=32, keys=64, head_dim=64, generator=inputs,
        maximum_absolute_error="Supply an allowed absolute error at the workload output.",
    )
    models = (resnet50, tiny_llama, smolvla)
    performance = {
        "latency": "Supply a latency budget and units.",
        "throughput": "Supply a required output rate and units.",
        "energy": "Supply an energy budget per completed workload.",
    }


# Evaluation bindings for the retained captures described in docs/design-derivation.md.
_EVALUATION = {
    "source": "merlin-full-model@e7df771e8d21a51d4a21a6eeaa50c1baa17a0006",
    "inputs": "examples/gemmini/numerics/MANIFEST.json",
    "manifest_sha256": "aa913c17afdc885a6c51648f2e298ede60f41bd599b883e6fd6630270da91b95",
    "selection": "examples/gemmini/numerics/sources.yaml",
}

_CAPTURES = {
    "resnet50": {
        "capture": "resnet50_v1_5",
        "capture_phases": {"model": "forward"},
        "quantization": {"calibration_count": 1024},
        "revision": "IMAGENET1K_V2",
    },
    "tiny_llama": {
        "quantization": {
            "calibration_count": 1024,
            "runtime_products": {
                "planes": {"softmax_output": 2, "softmax_partner": 2},
                "site_cosine_min": 0.947588,
                "site_rel_rmse_max": 0.457351,
            },
        },
        "revision": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    },
    "smolvla": {
        "quantization": {
            "calibration_count": 100,
            "runtime_products": {
                "planes": {"softmax_output": 2, "residual_operand": 2},
                "site_cosine_min": 0.999165,
                "site_rel_rmse_max": 0.057791,
            },
        },
        "revision": "c83c3163b8ca9b7e67c509fffd9121e66cb96205",
    },
}


def _tensor(tensor):
    return {"name": tensor.name, "dtype": tensor.dtype, "shape": list(tensor.shape)}


def _model(model):
    binding = deepcopy(_CAPTURES.get(model.id, {}))
    record = {
        "id": model.id,
        "phases": [phase.id for phase in model.phases],
        "capture": model.id,
        "quality": deepcopy(model.quality),
        "revision": {"unresolved": "Pin the held-out checkpoint and revision."},
        "dataset": dict(_EVALUATION) if binding else {
            "unresolved": "Freeze the split, samples and preprocessing.",
        },
        **binding,
    }
    if model.dependencies:
        record["dependencies"] = [list(dependency) for dependency in model.dependencies]
    if model.phases:
        record["observed_phases"] = [
            {
                "id": phase.id,
                "invocations": phase.invocations,
                "inputs": [_tensor(tensor) for tensor in phase.inputs],
                "outputs": [_tensor(tensor) for tensor in phase.outputs],
            }
            for phase in model.phases
        ]
        repeats = {phase.id: phase.invocations for phase in model.phases if phase.invocations > 1}
        if repeats:
            record["repeats"] = repeats
    return record


def _attention(kernel):
    bound = kernel.maximum_absolute_error
    if isinstance(bound, str):
        quality = {"unresolved": {"subject": "maximum_absolute_error", "reason": bound}}
    else:
        quality = {"maximum_absolute_error": bound}
    return {
        "id": "scaled_dot_product_attention",
        "kind": "tensor_case",
        "phases": ["attention"],
        "query_shape": [kernel.queries, kernel.head_dim],
        "key_shape": [kernel.keys, kernel.head_dim],
        "value_shape": [kernel.keys, kernel.head_dim],
        "operand_dtype": kernel.operand_dtype,
        "operand_bits": kernel.operand_bits,
        "score_dtype": kernel.score_dtype,
        "score_bits": kernel.score_bits,
        "result_dtype": kernel.result_dtype,
        "seed": kernel.generator.seed,
        "quality": quality,
    }


def application():
    authored = GemminiApplication
    kernel = authored.matmul
    return {
        "schema": "merlin.design.app",
        "target": "gemmini",
        "formats": FORMATS,
        "matmuls": [
            {"name": "three_panels", "mapping": "matmul", "m": 16, "k": 48, "n": 16, "input_bound": 3, "seed": 1},
            {"name": "partial_tiles", "mapping": "matmul", "m": 17, "k": 33, "n": 19, "input_bound": 3, "seed": 2},
            {"name": "declared_workload", "mapping": "matmul", "input_bound": 3,
             "m": kernel.m, "k": kernel.k, "n": kernel.n, "seed": kernel.generator.seed},
        ],
        "reference_kernels": {
            "declared_workload": {"algorithm": kernel.generator.algorithm, "inputs": list(kernel.input_names)},
        },
        "workloads": [*(_model(model) for model in authored.models), _attention(authored.attention)],
        "acceptance": {"kind": "exact_integer", "scope": "raw-i32 matrix products with bounded integer operands"},
        "unresolved": ["Availability of frozen evaluation payloads and whole-model execution remain "
                       "separate from these matrix test cases."],
    }
