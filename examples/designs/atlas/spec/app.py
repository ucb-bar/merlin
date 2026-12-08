"""Workloads at the application boundary, independent of the selected tile size."""

from spec import BF16_FORMAT, E4M3_FORMAT, FP32_FORMAT, Unresolved, application
from spec.dsl.intent.workloads import (
    CapturedWorkload, GeneratedInputs, ModelEvaluation, OutputEvaluation, Phase, Tensor, Workload, attention, matrix_product,
)


output_error = OutputEvaluation(Unresolved("maximum_absolute_error", "Supply an allowed output error."))
generator = GeneratedInputs(seed=1)
revision = Unresolved("model_revision", "Pin the held-out checkpoint and revision.")
dataset = Unresolved("application_dataset", "Freeze the split, samples and preprocessing.")
error_limits = Unresolved("numerical_acceptance", "Supply the held-out error limits.")


@application
class AtlasApplication:
    # Y[i,j] = sum_k A[i,k] * B[k,j]
    matmul = matrix_product(m=64, n=64, k=128, inputs=E4M3_FORMAT.dtype, result=FP32_FORMAT.dtype,
                            generator=generator, evaluation=output_error)
    # P = row_softmax(Q @ K.T / sqrt(head_dim)), Y = P @ V
    attention = attention(queries=32, keys=64, head_dim=64, inputs=BF16_FORMAT.dtype,
                          scores=FP32_FORMAT.dtype, result=FP32_FORMAT.dtype, generator=generator,
                          evaluation=output_error)
    dot_relu_add = CapturedWorkload.from_phases(
        "dot_relu_add_fanout", "qualification", "model2mlir",
        Phase("model", 1,
              inputs=tuple(Tensor(name, "bf16", (32, 32)) for name in ("activation", "weight", "residual")),
              outputs=tuple(Tensor(name, "bf16", (32, 32)) for name in ("sum", "relu"))),
    )
    models = tuple(ModelEvaluation(work, revision, dataset, error_limits) for work in (
        Workload("resnet50", "heldout", "model2mlir", ("forward",)),
        Workload("tiny_llama", "heldout", "model2mlir", ("prefill", "decode")),
        Workload("smolvla", "heldout", "model2mlir", ("prefix", "denoise", "action_decode"),
                 (("prefix", "denoise", "context"), ("denoise", "denoise", "action state"),
                  ("denoise", "action_decode", "final action state"))),
    ))
    performance = {
        "latency": Unresolved("latency", "Supply a latency budget and units."),
        "throughput": Unresolved("throughput", "Supply a required output rate and units."),
        "energy": Unresolved("energy", "Supply an energy budget per completed workload."),
    }
    inputs = Unresolved("application_capture_bindings", "Bind inputs, residency and completion boundaries.")
    quality = error_limits
