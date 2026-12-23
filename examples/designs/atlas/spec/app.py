"""Workloads at the application boundary, independent of the selected tile size."""

from dataclasses import dataclass

# The format of the matrix products. Neither matrix unit multiplies another.
FORMATS = {"default": "fp8"}


@dataclass(frozen=True)
class Unresolved:
    subject: str
    reason: str

    def record(self):
        return {"unresolved": {"subject": self.subject, "reason": self.reason}}


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]

    def record(self):
        return {"name": self.name, "dtype": self.dtype, "shape": list(self.shape)}


@dataclass(frozen=True)
class Phase:
    id: str
    invocations: int
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]


@dataclass(frozen=True)
class GeneratedInputs:
    seed: int


@dataclass(frozen=True)
class Matmul:
    m: int
    n: int
    k: int
    generator: GeneratedInputs


@dataclass(frozen=True)
class Attention:
    queries: int
    keys: int
    head_dim: int
    inputs: str
    scores: str
    result: str
    generator: GeneratedInputs
    evaluation: Unresolved


@dataclass(frozen=True)
class CapturedWorkload:
    """A model captured by the frontend whose phases the compiler observes."""
    id: str
    role: str
    frontend: str
    phases: tuple[Phase, ...]


@dataclass(frozen=True)
class Workload:
    id: str
    capture: str
    phases: tuple[str, ...]
    dependencies: tuple[tuple[str, str, str], ...] = ()
    capture_phases: tuple[tuple[str, str], ...] = ()  # application phase, captured program


@dataclass(frozen=True)
class ModelEvaluation:
    workload: Workload
    revision: str
    dataset: str
    quality: Unresolved


output_error = Unresolved("maximum_absolute_error", "Supply an allowed output error.")
generator = GeneratedInputs(seed=1)
revision = "Pin the model checkpoint and revision."
dataset = "Freeze samples, preprocessing and evaluation split."
error_limits = Unresolved("numerical_acceptance", "Define error limits and a held-out evaluation set.")


class AtlasApplication:
    # Y[i,j] = sum_k A[i,k] * B[k,j]
    matmul = Matmul(m=64, n=64, k=128, generator=generator)
    # P = row_softmax(Q @ K.T / sqrt(head_dim)), Y = P @ V
    attention = Attention(queries=32, keys=64, head_dim=64, inputs="bf16.raw", scores="fp32.raw",
                          result="fp32.raw", generator=generator, evaluation=output_error)
    dot_relu_add = CapturedWorkload(
        "dot_relu_add_fanout", "qualification", "model2mlir",
        (Phase("model", 1,
               inputs=tuple(Tensor(name, "bf16", (32, 32)) for name in ("activation", "weight", "residual")),
               outputs=tuple(Tensor(name, "bf16", (32, 32)) for name in ("sum", "relu"))),),
    )
    models = tuple(ModelEvaluation(work, revision, dataset, error_limits) for work in (
        Workload("resnet50", "resnet50_v1_5", ("forward",)),
        Workload("tiny_llama", "tiny_llama", ("prefill", "decode")),
        Workload("smolvla", "smolvla", ("prefix", "denoise", "action_decode"),
                 (("prefix", "denoise", "context"), ("denoise", "denoise", "action state"),
                  ("denoise", "action_decode", "final action state")),
                 (("prefix", "prefix_encode"), ("denoise", "flow_denoise"))),
    ))


def _model(evaluation):
    work = evaluation.workload
    record = {"id": work.id, "capture": work.capture, "phases": list(work.phases),
              "quality": evaluation.quality.record(),
              "revision": {"unresolved": evaluation.revision}, "dataset": {"unresolved": evaluation.dataset}}
    if work.dependencies:
        record["dependencies"] = [list(dependency) for dependency in work.dependencies]
    if work.capture_phases:
        record["capture_phases"] = dict(work.capture_phases)
    return record


def _attention(kernel):
    bits = {"bf16.raw": 16, "fp32.raw": 32}
    return {
        "id": "scaled_dot_product_attention", "kind": "tensor_case", "phases": ["attention"],
        "query_shape": [kernel.queries, kernel.head_dim], "key_shape": [kernel.keys, kernel.head_dim],
        "value_shape": [kernel.keys, kernel.head_dim],
        "operand_dtype": kernel.inputs, "operand_bits": bits[kernel.inputs],
        "score_dtype": kernel.scores, "score_bits": bits[kernel.scores], "result_dtype": kernel.result,
        "seed": kernel.generator.seed, "quality": kernel.evaluation.record(),
    }


def _captured(work):
    return {
        "id": work.id, "role": work.role, "phases": [phase.id for phase in work.phases],
        "observed_phases": [{"id": phase.id, "invocations": phase.invocations,
                             "inputs": [tensor.record() for tensor in phase.inputs],
                             "outputs": [tensor.record() for tensor in phase.outputs]} for phase in work.phases],
        "frontend": work.frontend,
    }


def application():
    authored = AtlasApplication
    kernel = authored.matmul
    return {
        "schema": "merlin.design.app", "target": "atlas", "formats": FORMATS,
        "matmuls": [{"name": "declared_workload", "mapping": "mxu0_matmul", "m": kernel.m, "k": kernel.k,
                     "n": kernel.n, "input_bound": None, "seed": kernel.generator.seed}],
        "workloads": [*(_model(model) for model in authored.models), _attention(authored.attention),
                      _captured(authored.dot_relu_add)],
        "acceptance": {"kind": "unresolved", "scope": "Supply output-quality limits before application admission."},
        "unresolved": ["Model checkpoint revisions, evaluation datasets and whole-model qualification remain "
                       "separate from these matrix test cases."],
    }
