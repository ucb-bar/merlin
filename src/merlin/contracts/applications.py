"""Application declarations for model captures, tensor probes and their acceptance criteria."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from string import ascii_letters, digits, hexdigits

from .views import Acceptance, Application, Record, requirements


@dataclass(frozen=True)
class RotaryScaling:
    """Stretch long wavelengths, interpolating between two cycles-per-context cutoffs."""

    factor: float
    original_context: int
    low_frequency_factor: float
    high_frequency_factor: float

    def __post_init__(self):
        if type(self.original_context) is not int or self.original_context <= 0:
            raise ValueError("rotary scaling needs a positive original context length")
        for value in (self.factor, self.low_frequency_factor, self.high_frequency_factor):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("rotary scaling parameters must be finite numbers")
        if self.factor < 1 or not 0 < self.low_frequency_factor < self.high_frequency_factor:
            raise ValueError("rotary scaling needs factor >= 1 and increasing positive cutoffs")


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

    def observe(self, tensor: Tensor) -> tuple[str, int]:
        """Bind an observed result by tensor, even if its position changes."""
        indices = [i for i, item in enumerate(self.outputs) if item == tensor]
        if len(indices) != 1:
            raise ValueError(f"{self.id}: expected exactly one output for {tensor.name}")
        return self.id, indices[0]

    def carries(self, consumer: Phase, *tensors: Tensor, label: str) -> tuple[str, str, str]:
        """Declare an edge only when both phases agree on each passed tensor."""
        if not tensors:
            raise ValueError("a phase dependency must carry at least one tensor")
        for tensor in tensors:
            self.observe(tensor)
            if consumer.inputs.count(tensor) != 1:
                raise ValueError(f"{consumer.id}: expected exactly one input for {tensor.name}")
        return self.id, consumer.id, label

    def initializes(self, consumer: Phase, *state: Tensor, label: str) -> tuple[tuple[str, str, str], ...]:
        """Pass initial state to a repeated phase, then carry its updated state between calls."""
        if self.id == consumer.id or type(consumer.invocations) is not int or consumer.invocations < 2:
            raise ValueError("initialization needs a distinct repeated consumer")
        if len(set(state)) != len(state):
            raise ValueError("duplicate state tensor")
        return self.carries(consumer, *state, label=label), consumer.carries(consumer, *state, label=label)

    def record(self) -> dict:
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
    """The run supplies a manifest path. The design pins its contents."""

    manifest_sha256: str

    def __post_init__(self):
        digest = self.manifest_sha256
        if not isinstance(digest, str) or len(digest) != 64 or not set(digest) <= set(hexdigits.lower()):
            raise ValueError("expected an evaluation manifest SHA-256 digest")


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


def quality(kind: str, *, outputs: tuple[tuple[str, int], ...], admission: tuple[Metric, ...], **options: object) -> dict:
    return dict(
        kind=kind,
        outputs=[dict(program=p, output=i) for p, i in outputs],
        admission=[metric.record() for metric in admission],
        **options,
    )


def unqualified_model(name: str, phases: tuple[str, ...], *, capture: str | None = None,
                      dependencies: tuple[tuple[str, str, str], ...] = (),
                      aliases: dict[str, str] | None = None) -> Record:
    """Declare a capture without implying a pinned checkpoint or numerical acceptance."""
    if not name or not phases or not all(phases) or len(set(phases)) != len(phases):
        raise ValueError("expected a model and distinct named phases")
    if aliases and (aliases.keys() - set(phases) or not all(aliases.values())):
        raise ValueError("expected aliases for known phases")
    for producer, consumer, label in dependencies:
        if producer not in phases or consumer not in phases or not label:
            raise ValueError("expected a labelled dependency between known phases")
    result: Record = {
        "id": name, "capture": capture or name, "phases": list(phases),
        "revision": {"unresolved": "Pin the model checkpoint and revision."},
        "dataset": {"unresolved": "Freeze samples, preprocessing and evaluation split."},
        "quality": {"unresolved": {
            "subject": "numerical_acceptance", "reason": "Define error limits and a held-out evaluation set.",
        }},
    }
    if dependencies:
        result["dependencies"] = [list(edge) for edge in dependencies]
    if aliases:
        result["capture_phases"] = dict(aliases)
    return result


class Capture:
    """Common phase names for models without a pinned evaluation roster."""

    @classmethod
    def standard(cls) -> tuple[Record, ...]:
        """Fresh unqualified model captures. A measured application supplies its own Model instead."""
        return cls.resnet50(), cls.tiny_llama(), cls.smolvla()

    @classmethod
    def unqualified(cls, target: str, reason: str) -> Application:
        """Request the standard model captures while keeping acceptance unresolved."""
        return workloads(target, probes=cls.standard(), acceptance=pending_accuracy(), unresolved=(reason,))

    @staticmethod
    def observe(name: str, kind: str, phase: Phase, *, seed: int) -> Record:
        """Observe every declared output of a single qualification phase."""
        return dict(id=name, kind=kind, seed=seed, role="qualification", frontend="model2mlir",
                    phases=[phase.id], observed_phases=[phase.record()])

    @staticmethod
    def resnet50() -> Record:
        return unqualified_model("resnet50", ("forward",), capture="resnet50_v1_5")

    @staticmethod
    def tiny_llama() -> Record:
        return unqualified_model("tiny_llama", ("prefill", "decode"))

    @staticmethod
    def smolvla() -> Record:
        return unqualified_model(
            "smolvla", ("prefix", "denoise", "action_decode"),
            dependencies=(
                ("prefix", "denoise", "context"),
                ("denoise", "denoise", "action state"),
                ("denoise", "action_decode", "final action state"),
            ),
            aliases={"prefix": "prefix_encode", "denoise": "flow_denoise"},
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
    input_bound: int | None
    mapping: str = "matmul"
    generator: str | None = None
    inputs: tuple[str, str] = ("a", "b")


def attention(*, queries: int, keys: int, head_dim: int, operand: tuple, score: tuple, result: tuple | str,
              seed: int, maximum_absolute_error: str) -> dict:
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


def exact_integer(scope: str) -> Acceptance:
    """Require bit equality on a named integer result."""
    return Acceptance(kind="exact_integer", scope=scope)


def pending_accuracy(scope: str = "Set whole-model accuracy bounds before admission.") -> Acceptance:
    """Record the missing acceptance criteria without admitting a workload."""
    return Acceptance(kind="unresolved", scope=scope)


def validate_acceptance(criteria: object, *, required: bool) -> None:
    if not required and criteria == {}:
        return
    if (not isinstance(criteria, dict) or criteria.get("kind") not in ("exact_integer", "unresolved")
            or not _named(criteria.get("scope"))):
        raise ValueError("app: acceptance requires an exact_integer or unresolved kind and a nonempty scope")


def device_errors(maximum: dict[str, float], *, scope: str) -> dict:
    """The largest error of a float computation that a device does in its own arithmetic, for each mapping.

    The reference is what the program computes. The metric is the relative error of the worst tile of the result
    (``merlin.testgen.qualification.panel``). Tests accept no error of a mapping without a limit. Placement reads no limits.
    """
    return dict(metric="tile_rel_l2", maximum=dict(maximum), scope=scope)


def accepted_device_error(design, mapping: str) -> float:
    """The declared error limit of a float computation on this mapping. Without one it is zero."""
    return design.application["acceptance"].get("device_errors", {}).get("maximum", {}).get(mapping, 0.0)


def workloads(target: str, *, matmuls: tuple[Matmul, ...] = (), probes: tuple[Record, ...] = (),
              acceptance: Acceptance | None = None,
              unresolved: tuple[str, ...], dataset: Dataset | None = None,
              models: tuple[Model, ...] = ()) -> Application:
    names = [*(m.id for m in models), *(m.name for m in matmuls), *(probe["id"] for probe in probes)]
    if len(names) != len(set(names)):
        raise ValueError("model, case and probe names must be unique")
    criteria = {} if acceptance is None else dict(acceptance)
    validate_acceptance(criteria, required=bool(names))
    references = {m.name: dict(algorithm=m.generator, inputs=list(m.inputs)) for m in matmuls if m.generator}
    cases = [{k: v for k, v in asdict(m).items() if k not in ("inputs", "generator")} for m in matmuls]
    result: Application = dict(
        schema="merlin.design.app",
        target=target,
        matmuls=cases,
        workloads=[*(model.record(dataset) for model in models), *probes],
        acceptance=criteria,
        unresolved=requirements(unresolved),
    )
    if references:
        result["reference_kernels"] = references
    return result


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def model_quality_gaps(row):
    """Return missing prerequisites for scoring a full application, independent of its target."""
    missing = []
    if not _named(row.get("revision")):
        missing.append("model revision")
    if not _named(row.get("capture")):
        missing.append("capture")
    if not row.get("dataset", {}).get("manifest_sha256"):
        missing.append("evaluation roster")
    quality = row.get("quality", {})
    if not _named(quality.get("kind")) or not quality.get("outputs"):
        missing.append("metric and observed outputs")
    if not any(not rule.get("report_only") for rule in quality.get("admission", ())):
        missing.append("quality bound")
    return missing


def require_model_quality(row):
    if gaps := model_quality_gaps(row):
        raise ValueError(f"{row['id']} has unresolved quality requirements: {', '.join(gaps)}")


def _validate_observations(row):
    """Recheck serialized observations, including snapshots loaded without the Python declarations."""
    observations = row.get("observed_phases", [])
    if not isinstance(observations, list) or any(not isinstance(p, dict) for p in observations):
        raise ValueError("expected a list of observed phases")
    if "observed_phases" in row and [p.get("id") for p in observations] != row["phases"]:
        raise ValueError("observed phases must match the ordered program phases")
    arity = {}
    for phase in observations:
        name = phase["id"]
        if set(phase) != {"id", "invocations", "inputs", "outputs"}:
            raise ValueError(f"{name}: invalid observed phase fields")
        count = phase["invocations"]
        if type(count) is not int or count != row.get("repeats", {}).get(name, 1):
            raise ValueError(f"{name}: inconsistent invocation count")
        for key in ("inputs", "outputs"):
            tensors = phase[key]
            if not isinstance(tensors, list):
                raise ValueError(f"{name}: expected a tensor list")
            names = set()
            for tensor in tensors:
                if (not isinstance(tensor, dict) or set(tensor) != {"name", "dtype", "shape"}
                        or not _named(tensor["name"]) or not _named(tensor["dtype"])
                        or not isinstance(tensor["shape"], list) or tensor["name"] in names):
                    raise ValueError(f"{name}: invalid or duplicate {key} tensor")
                names.add(Tensor(**tensor).name)
        arity[name] = len(phase["outputs"])
    quality = row.get("quality", {})
    if not isinstance(quality, dict) or not isinstance(quality.get("outputs", []), list):
        raise ValueError("invalid quality declaration")
    if "admission" in quality:
        rules = quality["admission"]
        if not isinstance(rules, list) or not rules or not quality.get("outputs") or not _named(quality.get("kind")):
            raise ValueError("admission requires quality rules, output kind and observed outputs")
        for rule in rules:
            if not isinstance(rule, dict) or not _named(rule.get("metric")):
                raise ValueError("expected a named quality metric")
            fields = rule.keys() & {"min", "max", "max_ratio_to_baseline", "max_regression"}
            if (len(fields) != 1 or any(type(rule[k]) not in (float, int) or isinstance(rule[k], float) and not isfinite(rule[k]) for k in fields)
                    or type(rule.get("report_only", False)) is not bool
                    or rule.get("aggregate", "mean") not in ("mean", "min", "max", "p90")):
                raise ValueError("expected one finite quality threshold and a supported aggregate")
    for output in quality.get("outputs", []):
        if not isinstance(output, dict) or set(output) != {"program", "output"}:
            raise ValueError("invalid quality output")
        program, index = output["program"], output["output"]
        if not _named(program) or type(index) is not int or not 0 <= index < arity.get(program, 0):
            raise ValueError(f"{program}: quality references a missing output")


def _validate_attention(row):
    name = row["id"]
    shapes = [row.get(key) for key in ("query_shape", "key_shape", "value_shape")]
    if any(not isinstance(s, list) or len(s) != 2 or any(type(n) is not int or n <= 0 for n in s)
           for s in shapes):
        raise ValueError(f"{name}: expected three positive rank-two attention shapes")
    query, key, value = shapes
    if query[1] != key[1] or key[0] != value[0] or len(row["phases"]) != 1:
        raise ValueError(f"{name}: incompatible attention operands or phases")
    if (not all(_named(row.get(k)) for k in ("operand_dtype", "score_dtype", "result_dtype"))
            or any(type(row.get(k)) is not int or row[k] < 1 for k in ("operand_bits", "score_bits"))
            or type(row.get("seed")) is not int or row["seed"] < 0):
        raise ValueError(f"{name}: attention requires operand formats, score precision and a seed")


_WORKLOAD_FIELDS = {
    "id", "phases", "capture", "capture_phases", "observed_phases", "dependencies", "repeats",
    "revision", "dataset", "quality", "quantization", "kind", "frontend", "role", "seed",
    "decoder", "expert", "activation", "routing", "query_shape", "key_shape", "value_shape",
    "operand_dtype", "operand_bits", "score_dtype", "score_bits", "result_dtype",
}


def validate_workloads(rows, matrix_names):
    """Enforce the same workload contract at design import and snapshot replay."""
    if not isinstance(rows, list):
        raise ValueError("expected a workload list")
    names = set(matrix_names)
    for row in rows:
        if not isinstance(row, dict) or not _named(row.get("id")):
            raise ValueError("expected a named workload")
        name = row["id"]
        if name in names or name in {".", ".."} or not set(name) <= set(ascii_letters + digits + "._-"):
            raise ValueError(f"expected a unique local workload name, got {name!r}")
        names.add(name)
        if unknown := row.keys() - _WORKLOAD_FIELDS:
            raise ValueError(f"{name}: unknown workload fields {sorted(unknown)}")
        phases = row.get("phases")
        if not isinstance(phases, list) or not phases or not all(map(_named, phases)):
            raise ValueError(f"{name}: expected named phases")
        for key in ("capture_phases", "repeats"):
            values = row.get(key, {})
            if not isinstance(values, dict) or values.keys() - set(phases):
                raise ValueError(f"{name}: {key} references an unknown phase")
        if not _named(row.get("capture", name)) or not all(map(_named, row.get("capture_phases", {}).values())):
            raise ValueError(f"{name}: invalid capture name")
        if any(type(n) is not int or n <= 0 for n in row.get("repeats", {}).values()):
            raise ValueError(f"{name}: invalid phase repeat count")
        edges = row.get("dependencies", [])
        if not isinstance(edges, list) or any(
            not isinstance(edge, list) or len(edge) != 3 or not all(map(_named, edge))
            or edge[0] not in phases or edge[1] not in phases for edge in edges
        ):
            raise ValueError(f"{name}: invalid phase dependency")
        if "decoder" in row:
            decoder = row["decoder"]
            if not isinstance(decoder, dict) or "rotary_scaling" not in decoder:
                raise ValueError(f"{name}: declare rotary_scaling or use None for unscaled frequencies")
            scaling = decoder["rotary_scaling"]
            if scaling is not None:
                try:
                    RotaryScaling(**scaling)
                except TypeError as exc:
                    raise ValueError(f"{name}: invalid rotary scaling fields") from exc
        if "dataset" in row:
            dataset = row["dataset"]
            if isinstance(dataset, dict) and set(dataset) == {"manifest_sha256"}:
                Dataset(**dataset)
            elif not isinstance(dataset, dict) or set(dataset) != {"unresolved"} or not _named(dataset["unresolved"]):
                raise ValueError(f"{name}: expected a dataset pin or an explicit unresolved reason")
        if {"query_shape", "key_shape", "value_shape"} & row.keys():
            _validate_attention(row)
        _validate_observations(row)
