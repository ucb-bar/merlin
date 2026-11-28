"""Matrix and attention kernels and the held-out Atlas model evaluation requirements."""

from spec import Unresolved, application
from spec.intent.workloads import (
    GeneratedInputs, ModelEvaluation, Workload, attention, matrix_product,
)

from .nums import OUTPUT_QUALITY, BF16_FORMAT, E4M3_FORMAT, FP32_FORMAT

INPUTS = GeneratedInputs(seed=1)

MATMUL = matrix_product(
    m=64, n=64, k=128, inputs=E4M3_FORMAT.dtype, result=FP32_FORMAT.dtype,
    generator=INPUTS, evaluation=OUTPUT_QUALITY,
)
ATTENTION = attention(
    queries=32, keys=64, head_dim=64, inputs=BF16_FORMAT.dtype,
    scores=FP32_FORMAT.dtype, result=FP32_FORMAT.dtype, generator=INPUTS, evaluation=OUTPUT_QUALITY,
)


WORKLOAD = Unresolved(
    "application_capture_bindings",
    "Bind captures, scenario operands, residency and completion boundaries.",
)

QUALITY = Unresolved(
    "numerical_acceptance",
    "Define error limits and a held-out evaluation set.",
)

MODEL_REVISION = Unresolved("model_revision", "Pin the held-out checkpoint and revision.")
DATASET = Unresolved("application_dataset", "Freeze the evaluation split, samples and preprocessing.")
MODELS = (
    Workload("resnet50", "heldout", "model2mlir", ("forward",)),
    Workload("tiny_llama", "heldout", "model2mlir", ("prefill", "decode")),
    Workload(
        "smolvla", "heldout", "model2mlir", ("prefix", "denoise", "action_decode"),
        (("prefix", "denoise", "context"), ("denoise", "denoise", "action state"),
         ("denoise", "action_decode", "final action state")),
    ),
)


@application
class AtlasApplication:
    """Mathematical kernels and held-out model evaluations at the application output."""

    matmul = MATMUL
    attention = ATTENTION
    models = tuple(ModelEvaluation(workload, MODEL_REVISION, DATASET, QUALITY) for workload in MODELS)
    performance = {
        "latency": Unresolved("latency", "Supply a workload latency budget and units."),
        "throughput": Unresolved("throughput", "Supply a required output rate and units."),
        "energy": Unresolved("energy", "Supply an energy budget per completed workload."),
    }
    inputs = WORKLOAD
    quality = QUALITY
