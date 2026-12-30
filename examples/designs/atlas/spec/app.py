"""Numerical probes and model captures independent of the selected tile size."""

from merlin.contracts.applications import (
    Capture,
    Matmul,
    Phase,
    Tensor,
    attention,
    pending_accuracy,
    workloads,
)
from merlin.contracts.views import Application, Record


def dot_relu_add() -> Record:
    """Both the rectified dot and its residual sum are observable."""
    def tensors(*names: str) -> tuple[Tensor, ...]:
        return tuple(Tensor(name, "bf16", (32, 32)) for name in names)

    phase = Phase("model", inputs=tensors("activation", "weight", "residual"), outputs=tensors("sum", "relu"))
    return Capture.observe("dot_relu_add_fanout", "dot_relu_add", phase, seed=1)


def application() -> Application:
    matrix = Matmul("declared_workload", m=64, k=128, n=64, mapping="mxu0_matmul", seed=1, input_bound=None)
    probe = attention(
        queries=32, keys=64, head_dim=64, seed=1,
        operand=("bf16.raw", 16), score=("fp32.raw", 32), result="fp32.raw",
        maximum_absolute_error="Supply an allowed output error.",
    )
    return workloads(
        "atlas",
        matmuls=(matrix,),
        probes=(
            *Capture.standard(),
            probe,
            dot_relu_add(),
        ),
        acceptance=pending_accuracy("Supply output-quality limits before application admission."),
        unresolved=(("Model checkpoint revisions, evaluation datasets and whole-model qualification remain "
                     "separate from these matrix test cases."),),
    )
