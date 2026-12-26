"""Application declarations for model captures, tensor probes and their acceptance criteria."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self):
        if not self.name or not self.dtype or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("expected a named tensor, a dtype and positive static dimensions")


@dataclass(frozen=True)
class Phase:
    id: str
    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]
    invocations: int = 1
    capture: str | None = None

    def record(self):
        def tensors(items):
            return [dict(name=t.name, dtype=t.dtype, shape=list(t.shape)) for t in items]

        if type(self.invocations) is not int or self.invocations < 1:
            raise ValueError(f"{self.id} needs a positive invocation count")
        return dict(
            id=self.id,
            invocations=self.invocations,
            inputs=tensors(self.inputs),
            outputs=tensors(self.outputs),
        )


@dataclass(frozen=True)
class Dataset:
    source: str
    inputs: str
    manifest_sha256: str
    selection: str


@dataclass(frozen=True)
class Calibration:
    count: int
    planes: tuple[tuple[str, int], ...] = ()
    min_cosine: float | None = None
    max_relative_rmse: float | None = None

    def record(self):
        if type(self.count) is not int or self.count < 1:
            raise ValueError("calibration requires a positive sample count")
        result = dict(calibration_count=self.count)
        if self.planes:
            if self.min_cosine is None or self.max_relative_rmse is None:
                raise ValueError("runtime products need both admission thresholds")
            result["runtime_products"] = dict(
                planes=dict(self.planes),
                site_cosine_min=self.min_cosine,
                site_rel_rmse_max=self.max_relative_rmse,
            )
        elif self.min_cosine is not None or self.max_relative_rmse is not None:
            raise ValueError("runtime thresholds require product planes")
        return result


@dataclass(frozen=True)
class Metric:
    metric: str
    aggregate: str = "mean"
    min: float | None = None
    max: float | None = None
    max_ratio_to_baseline: float | None = None
    report_only: bool = False

    def record(self):
        if sum(x is not None for x in (self.min, self.max, self.max_ratio_to_baseline)) != 1:
            raise ValueError(f"{self.metric} needs one comparison bound")
        return {k: v for k, v in asdict(self).items() if v is not None and v is not False}


def quality(kind, *, outputs, admission, **options):
    return dict(
        kind=kind,
        outputs=[dict(program=p, output=i) for p, i in outputs],
        admission=[metric.record() for metric in admission],
        **options,
    )


@dataclass(frozen=True)
class Model:
    id: str
    revision: str
    phases: tuple[Phase, ...]
    quality: dict
    calibration: Calibration
    dependencies: tuple[tuple[str, str, str], ...] = ()
    capture: str | None = None

    def record(self, dataset):
        phases = {p.id: p for p in self.phases}
        if not phases or len(phases) != len(self.phases):
            raise ValueError(f"{self.id} needs uniquely named phases")
        for producer, consumer, _ in self.dependencies:
            if producer not in phases or consumer not in phases:
                raise ValueError(f"{self.id} dependency names an unknown phase")
        for output in self.quality["outputs"]:
            phase = phases.get(output["program"])
            if phase is None or not 0 <= output["output"] < len(phase.outputs):
                raise ValueError(f"{self.id} references a missing output")
        result = dict(
            id=self.id,
            revision=self.revision,
            capture=self.capture or self.id,
            phases=list(phases),
            observed_phases=[p.record() for p in self.phases],
            dataset=asdict(dataset),
            quality=self.quality,
            quantization=self.calibration.record(),
        )
        if self.dependencies:
            result["dependencies"] = [list(edge) for edge in self.dependencies]
        if captures := {p.id: p.capture for p in self.phases if p.capture}:
            result["capture_phases"] = captures
        if repeats := {p.id: p.invocations for p in self.phases if p.invocations > 1}:
            result["repeats"] = repeats
        return result


@dataclass(frozen=True)
class Matmul:
    name: str
    m: int
    k: int
    n: int
    seed: int
    input_bound: int
    mapping: str = "matmul"
    generator: str | None = None
    inputs: tuple[str, str] = ("a", "b")


def attention(*, queries, keys, head_dim, operand, score, result, seed, maximum_absolute_error):
    """One unbatched Q @ K.T followed by softmax and the product with V."""
    quality = (
        dict(unresolved=dict(subject="maximum_absolute_error", reason=maximum_absolute_error))
        if isinstance(maximum_absolute_error, str)
        else dict(maximum_absolute_error=maximum_absolute_error)
    )
    return dict(
        id="scaled_dot_product_attention",
        kind="tensor_case",
        phases=["attention"],
        query_shape=[queries, head_dim],
        key_shape=[keys, head_dim],
        value_shape=[keys, head_dim],
        operand_dtype=operand[0],
        operand_bits=operand[1],
        score_dtype=score[0],
        score_bits=score[1],
        result_dtype=result,
        seed=seed,
        quality=quality,
    )


def workloads(target, *, dataset, models, matmuls, probes, acceptance, unresolved):
    names = [*(m.id for m in models), *(m.name for m in matmuls), *(probe["id"] for probe in probes)]
    if len(names) != len(set(names)):
        raise ValueError("model, case and probe names must be unique")
    references = {m.name: dict(algorithm=m.generator, inputs=list(m.inputs)) for m in matmuls if m.generator}
    cases = [{k: v for k, v in asdict(m).items() if k not in ("inputs", "generator")} for m in matmuls]
    return dict(
        schema="merlin.design.app",
        target=target,
        matmuls=cases,
        reference_kernels=references,
        workloads=[*(model.record(dataset) for model in models), *probes],
        acceptance=acceptance,
        unresolved=list(unresolved),
    )
