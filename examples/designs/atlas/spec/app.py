"""Numerical probes and model captures independent of the selected tile size."""

from merlin.contracts.applications import Capture, Matmul, Phase, Tensor, attention, device_errors, workloads
from merlin.contracts.views import Application, Record


def dot_relu_add() -> Record:
    """Both the rectified dot and its residual sum are observable."""
    def tensors(*names: str) -> tuple[Tensor, ...]:
        return tuple(Tensor(name, "bf16", (32, 32)) for name in names)

    phase = Phase("model", inputs=tensors("activation", "weight", "residual"), outputs=tensors("sum", "relu"))
    return dict(
        id="dot_relu_add_fanout", kind="dot_relu_add", seed=1, role="qualification", frontend="model2mlir",
        phases=[phase.id], observed_phases=[phase.record()],
    )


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
            Capture.resnet50(), Capture.tiny_llama(), Capture.smolvla(),
            probe,
            dot_relu_add(),
        ),
        acceptance=dict(
            kind="unresolved", scope="Supply output-quality limits before application admission.",
            device_errors=device_errors(
                {"mxu0_matmul": 0.5} | dict.fromkeys((
                    "mxu1_matmul", "bias", "subtract", "scale", "maximum", "minimum", "relu", "exp", "reciprocal", "square",
                    "sqrt", "tanh", "sin", "cos"), 2.0**-4),
                scope=("Matrix products of FP8 numbers with a BF16 result, and BF16 lanes. The limit of mxu0_matmul is "
                       "provisional: the array counts subnormal FP8 operands as zero, so weights below 2**-6 are lost. A mel "
                       "filter bank of width 32 has an error of up to 0.34, other modules stay below 2**-4.")),
        ),
        unresolved=(("Model checkpoint revisions, evaluation datasets and whole-model qualification remain "
                     "separate from these matrix test cases."),),
    )
