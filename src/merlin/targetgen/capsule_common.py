"""Shared, target-agnostic capsule I/O for the capsule runners.

`capsule_runner` (spike/verilator oracle) and a SIMT target's own capsule runner (cyclotron oracle) had
byte-identical copies of these helpers. They are the single source now; both runners import them (the
oracle-specific `run_capsule`/`run_suite` stay per-runner). Kept in `targetgen` (library), not in the
experiment harness, since the library runners are the consumers.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from merlin.verify.lean_emission_context import observe_emission

if TYPE_CHECKING:
    from aet.core.run_paths import RunPaths

    from merlin.compile.scheduling.configuration_ir import ConfigurationIRSelection

from .contract import schemas


def _target_consumer_record(pkg):
    """A package transport promise, never instruction or execution authority."""
    from .package_runtime import CertFailure

    from .shared_pass_contract import validate_target_ir_consumer_declaration

    try:
        return validate_target_ir_consumer_declaration(pkg.manifest)
    except ValueError as error:
        raise CertFailure("contract", _cat("STRUCTURAL_INVARIANT_VIOLATION"), str(error)) from error


def _configuration_selection_record(selection):
    from merlin.compile.scheduling.configuration_ir import ConfigurationIRSelection

    if type(selection) is not ConfigurationIRSelection:
        raise ValueError("target configuration requires the original typed selection")
    selection.revalidate()
    return json.loads(json.dumps(selection.record(), sort_keys=True, allow_nan=False))


def _schedule_selection_record(selection):
    from merlin.llvmlower.target_schedule import TargetScheduleSelection

    if type(selection) is not TargetScheduleSelection:
        raise ValueError("target scheduling requires the original typed selection")
    selection.revalidate()
    return json.loads(json.dumps(selection.record(), sort_keys=True, allow_nan=False))


def _configuration_file(path):
    from merlin.common.digest import sha256_file

    path = Path(path)
    if path.is_symlink() or not path.is_file() or any(parent.is_symlink() for parent in path.parents):
        raise ValueError("target configuration requires unchanged direct regular artifact files")
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def revalidate_target_configuration(pkg, generated, selection, *, expected_receipt_sha256):
    """Reopen the caller-pinned transport receipt and every consumed artifact.

    This proves invocation/file custody, not arbitrary consumer equivalence or
    instruction semantics. The caller retains the original receipt digest.
    """
    return _revalidate_target_transport(
        pkg,
        generated,
        selection,
        expected_receipt_sha256=expected_receipt_sha256,
        filename="target_configuration.json",
        schema="merlin.target_configuration_transport.v1",
        selection_record=_configuration_selection_record,
    )


def revalidate_target_schedule(pkg, generated, selection, *, expected_receipt_sha256):
    """Reopen the original selected schedule transport, not a saved verdict."""
    return _revalidate_target_transport(
        pkg,
        generated,
        selection,
        expected_receipt_sha256=expected_receipt_sha256,
        filename="target_schedule.json",
        schema="merlin.target_schedule_transport.v1",
        selection_record=_schedule_selection_record,
    )


def _revalidate_target_transport(
    pkg, generated, selection, *, expected_receipt_sha256, filename, schema, selection_record
):
    from merlin.common.digest import sha256_file
    from merlin.common.strict_json import loads

    receipt = Path(generated) / filename
    pin = _configuration_file(receipt)
    if pin["sha256"] != expected_receipt_sha256:
        raise ValueError("target configuration receipt changed after publication")
    document = loads(receipt.read_text())
    if (
        type(document) is not dict
        or document.get("schema") != schema
        or document.get("selection") != selection_record(selection)
        or document.get("consumer") != _target_consumer_record(pkg)
        or document.get("owner_sha256") != sha256_file(Path(__file__))
    ):
        raise ValueError("target configuration transport selection or implementation changed")
    for pin in document["files"].values():
        if _configuration_file(pin["path"]) != pin:
            raise ValueError("target configuration source or consumed output changed")
    return document


class _TargetConfigurationInvocation:
    """One original selection and immutable files across public invocations."""

    receipt_name = "target_configuration.json"
    receipt_schema = "merlin.target_configuration_transport.v1"
    report_name = "configuration"
    selection_record = staticmethod(_configuration_selection_record)
    revalidate_receipt = staticmethod(revalidate_target_configuration)

    def __init__(self, pkg, selection):
        self.pkg, self.selection = pkg, selection
        self.consumer = _target_consumer_record(pkg)
        self.record = self.selection_record(selection)
        if self.consumer["target"] != selection.selected_contracts.target:
            raise ValueError("target configuration selected facts and package target disagree")
        self.files = {}
        self.result = None

    def verify(self):
        if self.consumer != _target_consumer_record(self.pkg) or self.record != self.selection_record(self.selection):
            raise ValueError("target configuration consumer or original selection changed during emission")
        for pin in self.files.values():
            if _configuration_file(pin["path"]) != pin:
                raise ValueError("target configuration immutable source changed during emission")
        if self.result is not None:
            self.result.revalidate()

    def remember(self, role, path):
        self.files[role] = _configuration_file(path)

    def transform(self, original, selected):
        from merlin.transforms.certificates import ir_text

        self.remember("original_target", original)
        self.verify()
        self.result = self.selection.apply(self.selection.parse(Path(original).read_text()))
        self.verify()
        if Path(selected).exists() or Path(selected).is_symlink():
            raise ValueError("target selection requires fresh host-owned output paths")
        Path(selected).write_text(ir_text(self.result.module), encoding="utf-8")
        self.remember("selected_target", selected)
        self.verify()

    def publish(self, generated, cb_path, artifact_path):
        from merlin.common.digest import sha256_file

        self.remember("command_buffer", cb_path)
        self.remember("target_artifact", artifact_path)
        self.verify()
        document = {
            "schema": self.receipt_schema,
            "selection": self.record,
            "consumer": self.consumer,
            "files": self.files,
            self.report_name: self.result.report,
            "owner_sha256": sha256_file(Path(__file__)),
            "scope": "original selection and actual passed-file/output custody; consumer semantic equivalence unproved",
        }
        payload = json.dumps(document, sort_keys=True, allow_nan=False, indent=2) + "\n"
        path = Path(generated) / self.receipt_name
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        self.verify()
        digest = hashlib.sha256(payload.encode()).hexdigest()
        self.revalidate_receipt(self.pkg, generated, self.selection, expected_receipt_sha256=digest)


class _TargetScheduleInvocation(_TargetConfigurationInvocation):
    """The same consumed-file path, with the existing full schedule compiler."""

    receipt_name = "target_schedule.json"
    receipt_schema = "merlin.target_schedule_transport.v1"
    report_name = "schedule"
    selection_record = staticmethod(_schedule_selection_record)
    revalidate_receipt = staticmethod(revalidate_target_schedule)


def verify_capture_tool(directory: Path, capsule: dict) -> None:
    """Verify an optional frozen capture package without claiming loader closure.

    Older capsules do not carry this receipt. A capsule that does claim a
    selected installed package must carry both its exact record and wheel.
    """
    selected = capsule.get("capture_tool")
    if selected is None:
        return
    if not isinstance(selected, dict):
        raise ValueError("capsule capture-tool identity is malformed")
    if selected.get("status") == "not_available":
        return
    if selected.get("status") != "verified_selected_package":
        raise ValueError("capsule capture-tool status is unsupported")

    def member(name: object) -> Path:
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("capsule capture-tool member path is unsafe")
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"capsule capture-tool member is absent or indirect: {name}")
        return path

    sidecar = member(selected.get("path"))
    raw = sidecar.read_bytes()
    if hashlib.sha256(raw).hexdigest() != selected.get("sha256"):
        raise ValueError("capsule capture-tool record bytes changed")
    try:
        record = json.loads(raw)
        wheel_identity = record["wheel"]
        module_identity = record["modules"]
        if record.get("schema") != "merlin.capsule_capture_tool.v1" or record.get("status") != selected["status"]:
            raise ValueError("capsule capture-tool record identity changed")
        wheel = member(wheel_identity["path"])
        payload = wheel.read_bytes()
        if len(payload) != wheel_identity["bytes"] or hashlib.sha256(payload).hexdigest() != wheel_identity["sha256"]:
            raise ValueError("capsule capture-tool wheel bytes changed")
        if not isinstance(module_identity, dict) or not module_identity:
            raise ValueError("capsule capture-tool module inventory is absent")
        with zipfile.ZipFile(wheel) as archive:
            modules = sorted(name for name in archive.namelist() if name.startswith("m2m/") and name.endswith(".py"))
            if modules != sorted(module_identity):
                raise ValueError("capsule capture-tool wheel module set changed")
            for name in modules:
                source = archive.read(name)
                identity = module_identity[name]
                if len(source) != identity["bytes"] or hashlib.sha256(source).hexdigest() != identity["sha256"]:
                    raise ValueError(f"capsule capture-tool wheel module changed: {name}")
    except (OSError, KeyError, TypeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise ValueError(f"capsule capture-tool cannot be verified: {exc}") from exc


#: Statuses that are NOT a measurement of the submission, and so belong in neither the numerator nor
#: the denominator of a score. Each is a different reason the capsule produced no verdict:
#:   not_graded      the target's contract declares no capability for it -- it can never pass
#:   gated           its own gate deferred it (a whole-model capstone waiting on the op suite)
#:   screened_only   it cleared the cheap screen and the certify budget stopped before the gold tier
#:   budget_exhausted  it started and its wall-clock ceiling ran out before it finished
#:   cert_not_measured its elaborated-RTL tier was ATTEMPTED and produced no verdict (no completion
#:                     witness, no engine, or killed on the clock), so the cheaper tiers that did pass
#:                     are a screen and a screen may never certify -- see `tier_integrity`
#:
#: Counting any of them as a FAILURE is what makes ``all_pass`` unreachable, which disables an agent
#: loop's only early exit and turns every run into a fixed-price purchase of its whole round budget.
#: Counting one as a PASS would be a phantom certification. They are excluded and listed BY NAME.
#: ``infrastructure_fault`` is here for the same reason as the rest and one more: it is not a
#: measurement of the submission, so counting it as a failure would attribute a harness bug to the
#: agent. It is NOT enough on its own, though -- excluding rows from the denominator can leave a
#: 2-of-33 grade reading "2/2, all_pass", so :func:`capsule_grade.grade` also forces ``gradeable``
#: False whenever any row carries it. Never measured AND never reported as success.
NOT_MEASURED_STATUSES = (
    "not_graded",
    "gated",
    "screened_only",
    "budget_exhausted",
    "infrastructure_fault",
    "cert_not_measured",
)


def _flat(nested) -> list:
    """Preserve row-major scalar order across logical ranks and dense readback rows."""
    if not isinstance(nested, (list, tuple)):
        return [nested]  # a rank-0 output reads back as a bare scalar
    out: list = []
    for value in nested:
        if isinstance(value, list):
            out.extend(_flat(value))
        else:
            out.append(value)
    return out


def _stderr_excerpt(stderr: str, limit: int = 400) -> str:
    """An excerpt of a failing tool's stderr that keeps BOTH ends.

    ``stderr[-400:]`` is the obvious choice and it is wrong for the commonest case. A one-line parser
    error prefixed by a long absolute path gets its head cut, so the reader is handed ``seError: /scratch/
    .../input.interface.mlir`` -- the exception TYPE gone and the path kept, which is exactly backwards.
    A Python traceback wants its tail; a compiler diagnostic wants its head. Keep both and mark the gap.
    """
    stderr = stderr or ""
    if len(stderr) <= limit:
        return stderr
    head = limit // 2
    tail = limit - head - 20
    return f"{stderr[:head]}\n  [... {len(stderr) - head - tail} chars elided ...]\n{stderr[-tail:]}"


def _cat(name: str):
    """Resolve a FailureCategory by name, tolerant to the enum's membership."""
    from aet.core.failures import FailureCategory

    try:
        return getattr(FailureCategory, name)
    except AttributeError:
        return FailureCategory.RUNNER_CRASH


def validate_interface_tensor_dtypes(cb: dict, interface_mlir: str) -> None:
    """Require the command buffer to preserve every interface tensor's logical dtype.

    ``physical`` describes how bytes of the *same logical tensor* are laid out for readback.  It is
    not permission to narrow an interface result and let the oracle decode fewer bytes.  Without this
    binding check a backend can, for example, replace an ``f32`` result with ``bf16`` storage, attach
    an ignored ``logical_dtype`` hint, and have the independent oracle compare numerically equal BF16
    values instead of verifying the declared 32-bit ABI.

    Dtype aliases are resolved through the shared format registry, so MLIR spellings such as
    ``f8E4M3FN`` remain equivalent to the command-buffer spelling ``fp8_e4m3``.  Plain machine types
    (for example ``i32``/``int32``) are compared by signedness family and width.  Non-``merlin_iface``
    inputs are left to their own frontend contract.
    """
    if "merlin_iface." not in interface_mlir:
        return

    from merlin.common import quant_formats as qf

    from .contract.interface_emit import InterfaceGrammarError, parse_interface_mlir

    try:
        declared = parse_interface_mlir(interface_mlir)
    except InterfaceGrammarError as exc:
        raise schemas.ContractViolation(f"cannot bind command-buffer tensors to the interface: {exc}") from exc

    def identity(token: object) -> tuple[str, object]:
        key = str(token)
        if key.startswith("torch."):
            key = key[len("torch.") :]
        if qf.has(key):
            return "format", qf.get(key).name
        bits = qf.machine_bits(key)
        if bits is None:
            return "opaque", key
        for prefix, family in (
            ("float", "float"),
            ("uint", "uint"),
            ("int", "int"),
            ("f", "float"),
            ("u", "uint"),
            ("i", "int"),
        ):
            if key.startswith(prefix) and key[len(prefix) :].isdigit():
                return family, bits
        return "opaque", key

    emitted = cb.get("tensors") or {}
    problems: list[str] = []
    for name, expected in declared.get("tensors", {}).items():
        actual = emitted.get(name)
        if not isinstance(actual, dict):
            continue
        want, got = expected.get("dtype"), actual.get("dtype")
        if identity(want) != identity(got):
            problems.append(f"tensor {name!r} changes logical dtype from interface {want!r} to command buffer {got!r}")
    if problems:
        raise schemas.ContractViolation("command-buffer/interface ABI mismatch: " + "; ".join(problems))


def _source_results(names: list[str], source: str) -> dict[str, tuple[list[int], str]] | None:
    """``(shape, dtype)`` of each result of the source program, under the name the buffer gives it."""
    from .contract import harness_render

    if "merlin_iface." in source:
        from .contract.interface_emit import InterfaceGrammarError, parse_interface_mlir

        try:
            declared = parse_interface_mlir(source)
            results = harness_render.logical_outputs(declared, harness_render.logical_abi().published_by)
            buffers = [harness_render._output_buffer(declared, name) for name in results]
        except (InterfaceGrammarError, harness_render.HarnessRenderError):
            return None
        return {buffer.name: (list(buffer.shape), buffer.dtype) for buffer in buffers}
    from merlin.common.mlir_query import forward_signature

    try:
        results = forward_signature(source)[1]
    except Exception:  # noqa: BLE001 -- not a program with one typed entry function: nothing to compare
        return None
    # A plain function does not name its results: the buffer lists them in the function's order.
    return dict(zip(names, results, strict=False))


def validate_result_types(cb: dict, source: str) -> None:
    """Require the results of the source program, each with its shape and dtype, and no others.

    The value comparison flattens, because the console does, so a transposed or flattened result with
    the right numbers in the right order would pass it. It also reads only the results it expects, so
    an extra one would raise the CPU-work budget unseen. A source without readable result types is
    left to its other checks, and so is a missing result, which the value comparison names.
    """
    from merlin.common import quant_formats as qf

    from .contract import harness_render

    tensors = cb.get("tensors") or {}
    names = (cb.get("kernel_abi") or {}).get("outputs") or harness_render.logical_outputs(
        cb, harness_render.logical_abi().published_by
    )
    expected = _source_results(names, source) if names else None
    problems = []
    for name in names if expected is not None else ():
        if name not in expected:
            problems.append(f"the source program does not return {name!r}")
            continue
        got = tensors.get(name) or {}
        if not isinstance(got.get("shape"), list):
            continue
        shape, dtype = expected[name]
        same_type = got.get("dtype") == dtype or (
            qf.has(str(got.get("dtype"))) and qf.has(dtype) and qf.get(got["dtype"]) == qf.get(dtype)
        )
        if got["shape"] != shape or not same_type:
            problems.append(
                f"result {name!r} must be {shape} of {dtype}, as the source program returns it, "
                f"and it is declared {got['shape']} of {got.get('dtype')}"
            )
    if problems:
        raise schemas.ContractViolation("command-buffer/interface ABI mismatch: " + "; ".join(problems))


def load_capsule(capsule_dir: str | Path, *, contract: str | Path | None = None) -> dict:
    """Load + validate a capsule.yaml; stamp its directory for interface-MLIR resolution."""
    d = Path(capsule_dir)
    cap = yaml.safe_load((d / "capsule.yaml").read_text(encoding="utf-8"))
    try:
        schemas.validate_capsule(cap, contract=contract)
    except schemas.ContractViolation as e:
        # Fail closed on a schema-invalid capsule (a corpus bug must surface, never be silently dropped),
        # but name the offending capsule so a discovery-time crash is instantly diagnosable.
        raise schemas.ContractViolation(f"capsule '{d.name}' ({d}): {e}") from e
    verify_capture_tool(d, cap)
    cap["__dir__"] = str(d)
    return cap


def tier_status(entry) -> str | None:
    """The status of one tier record, whichever shape it arrived in.

    An OP capsule records a tier as a dict (``{"status": ..., "cycles": ..., "derived_from_rtl": ...}``);
    a MODEL capsule records it as a bare ``"pass"``/``"fail"`` string. Both aggregators assumed the dict,
    which was survivable only while model capsules were always `gated` and so never reached them. The
    first submission to clear the op gate crashed the grade with ``'str' object has no attribute 'get'``
    -- AFTER every capsule had been simulated, so the run burned its full wall-clock and wrote no score.
    One normalizer, used by every reader, rather than each one re-deciding what a tier looks like."""
    if isinstance(entry, dict):
        return entry.get("status")
    return entry if isinstance(entry, str) else None


def tier_field(entry, field: str):
    """A named field of a tier record, or ``None`` when the record is the bare-string form."""
    return entry.get(field) if isinstance(entry, dict) else None


def oracle_kind(oracle):
    """The oracle's PROVENANCE STRING, whichever shape it arrived in.

    An adapter reports its oracle either as a bare string (``"<target>-spike"``) or as a record
    (``{"kind": ..., "derived_from_rtl": ..., "fidelity": ...}``) — the record form exists so an oracle
    can state whether it is elaborated RTL rather than leaving that to be guessed from its tier name.
    Callers that only want the human-readable identity go through here, so enriching an adapter never
    turns a recorded string field into a dict.
    """
    if isinstance(oracle, dict):
        return oracle.get("kind")
    return oracle


def discover_capsules(root, *, labels: set[str] | None = None, contract: str | Path | None = None) -> list[dict]:
    """Load every capsule under ``root`` (recursively), optionally filtered by label.

    ``root`` is one path OR several. Several, because a target's graded suite is not one directory: the
    capsules are split by KIND into sibling categories (``isa`` / ``layers`` / ``model_slices``), and a
    caller that passes only the primary one silently grades a subset. Passing their common parent instead
    is not the fix — that parent also contains OTHER targets' corpora, which would both leak foreign
    capsules in and (today) fail to load at all.

    Duplicates are dropped by capsule directory, so overlapping roots cost nothing and cannot
    double-count a capsule into the denominator.
    """
    roots = [root] if isinstance(root, (str, Path)) else list(root)
    caps, seen = [], set()
    for r in roots:
        for cy in sorted(Path(r).rglob("capsule.yaml")):
            if cy.parent in seen:
                continue
            seen.add(cy.parent)
            cap = load_capsule(cy.parent, contract=contract)
            if labels is None or cap.get("label") in labels:
                caps.append(cap)
    return caps


def make_run_paths(
    runs_root: str | Path, run_id: str, *, suite: str, target: str, dtype: str, benchmark: str
) -> RunPaths:
    """Build the per-run RunPaths (via RunSpec) and create its directory scaffold.

    ``runs_root`` is RESOLVED to an absolute path first. The grader runs capsules on threads and some of
    them enter a context that chdirs the process into another tree (mlc resolves its arc artifacts
    relative to its own root), so a run path kept relative is resolved against whatever directory the
    process happens to be in when a sibling thread writes. Measured: a suite died on
    ``FileNotFoundError: .../capsule_result.json`` after the capsule had already run, with the directory
    plainly present on disk — it had been created in one cwd and written from another."""
    from aet.core.run_paths import RunPaths
    from aet.core.run_spec import RunSpec

    spec = RunSpec(
        project="merlin",
        suite=suite,
        method=run_id,
        seed=0,
        run_id=run_id,
        project_root=Path(runs_root).resolve(),
        tracking_mode="local",
        target=target,
        dtype=dtype,
        benchmark=benchmark,
    )
    paths = RunPaths.from_spec(spec, run_id)
    for dd in (paths.run_path, paths.logs, paths.artifacts_dir, paths.generated, paths.contracts):
        dd.mkdir(parents=True, exist_ok=True)
    return paths


def run_entrypoints(
    pkg,
    package_dir: str | Path,
    capsule: dict,
    paths,
    *,
    contract: str | Path | None,
    timeout: int,
    fourth_output_name: str,
    additional_forbidden: tuple[str, ...] = (),
):
    """Shared ABI front half: build the package (if needed) and run the 4 contract entrypoints
    (parse -> lower_interface_to_target -> emit_command_buffer -> lower_target_to_llvm), writing the
    standard artifacts and validating the command buffer. Returns ``(pkg, cb, fourth_text)`` where
    ``fourth_text`` is the lower_target_to_llvm stdout (written to ``fourth_output_name`` — the target
    dialect chooses LLVM-dialect MLIR vs a SIMT kernel). Raises CertFailure on any plane failure.
    The oracle tiers (L2+) are the caller's, since they diverge per target.

    The entrypoint walk itself is :func:`lower_interface`, which a whole model's compute groups go
    through too: this function is the capsule route's half of it (build the package, resolve the
    staged interface) and nothing more.
    """
    from .package_runtime import (
        INFRASTRUCTURE_PLANE,
        CertFailure,
        InfraCategory,
        InfraFailure,
        build_package,
        integrity_scan,
        load_package,
    )

    if pkg is None:
        pkg = load_package(package_dir, contract=contract)
        integrity_scan(pkg, **({"additional_forbidden": additional_forbidden} if additional_forbidden else {}))
        build_package(pkg)
    if not pkg.tool.exists():
        raise CertFailure("build", _cat("ELABORATION_ERROR"), f"tool missing: {pkg.tool}")

    iface_rel = capsule.get("interface_mlir", "capsule.interface.mlir")
    cap_dir = Path(capsule["__dir__"]) if "__dir__" in capsule else None
    iface_path = (cap_dir / iface_rel) if cap_dir is not None else Path(iface_rel)
    if not iface_path.is_file():
        # WHOSE fault is a missing interface MLIR? Two different answers, and conflating them cost a run
        # its official verdict. If the capsule's own staged DIRECTORY is gone, the cohort was never
        # materialized -- or was collected out from under this grade, which is the measured case: the
        # grader resolves the cohort symlink to a concrete staging dir once and reads capsules from it for
        # the whole grade, and a sibling materialization rmtree'd that dir 20 s in. Every capsule after
        # that was recorded `schema / structural_invariant_violation`, i.e. "your package is structurally
        # invalid", 31 times, for a submission that had just scored 33/34. That is an INFRASTRUCTURE
        # fault: nothing about the submission was measured, and it must never be spelled like a verdict.
        # Only a capsule dir that IS present, with the interface file missing inside it, is a genuine
        # corpus/schema defect -- and that one stays exactly as it was.
        if cap_dir is not None and not cap_dir.is_dir():
            raise InfraFailure(
                INFRASTRUCTURE_PLANE,
                InfraCategory.COHORT_NOT_MATERIALIZED,
                f"staged capsule input is missing: the cohort was not materialized (or its staging "
                f"directory was removed mid-grade). Expected capsule directory {cap_dir} (for "
                f"{iface_path.name}) does not exist. This is a harness/staging fault, NOT a defect in "
                f"the graded submission, and nothing about the submission was measured for this "
                f"capsule; re-materialize the cohort and re-grade.",
            )
        raise CertFailure(
            "schema", _cat("STRUCTURAL_INVARIANT_VIOLATION"), f"capsule interface MLIR not found: {iface_path}"
        )
    cb, artifact = lower_interface(
        pkg, iface_path, paths.generated, contract=contract, timeout=timeout, artifact_name=fourth_output_name
    )
    try:
        validate_result_types(cb, iface_path.read_text(encoding="utf-8"))
    except schemas.ContractViolation as error:
        raise CertFailure("command_buffer_schema", _cat("PROTOCOL_VIOLATION"), str(error)) from error
    return pkg, cb, artifact


def unfenced_memory_reads(cb: dict) -> list[dict]:
    """Memory-chained commands with no FENCE between them, when the buffer's target obliges one.

    Read from the target's selected capability contract (``hazard_resolution: explicit`` with
    ``must_fence_dram_read_after_write``); a target whose contract is not selectable here obliges
    nothing this check can state, and its buffers are left to the target's own oracle.
    """
    from merlin.runtime.fences import fence_violations, requires_fences
    from merlin.targetgen.target_registry import load_contract

    target = cb.get("target") if isinstance(cb, dict) else None
    if not isinstance(target, str) or not target:
        return []
    try:
        capability = load_contract(target)
    except (KeyError, LookupError, FileNotFoundError):
        return []  # no selected capability contract: no obligation is stated to enforce
    return fence_violations(cb) if requires_fences(capability) else []


@observe_emission
def lower_interface(
    pkg,
    interface: str | Path,
    generated: str | Path,
    *,
    contract: str | Path | None,
    timeout: int,
    invoke=None,
    artifact_name: str = "lowered.llvm.mlir",
    overlap: bool = False,
    memo: dict | None = None,
    target_configuration: ConfigurationIRSelection | None = None,
    target_schedule=None,
    shared_pass_requirement: dict | None = None,
) -> tuple[dict, str]:
    """ONE stated ``merlin_iface`` capsule through the package's own entrypoints -> (buffer, artifact).

    THE CAPSULE ROUTE AND THE MODEL ROUTE ARE THE SAME JOB and used to be two implementations of it.
    `llvmlower.whole_program` put each compute group of a captured model to the package by writing
    the interface and calling ONE entrypoint, with no ``parse``, no ``lower_interface_to_target``, no
    contract validation of what came back and -- for every package that does not declare the optional
    bundle, which was all 76 in this tree when this was written -- no target artifact at all. So a
    group could splice a buffer the grader would have refused, and the whole-model artifact a
    performance arm reads was a file of placeholders. A capsule and a model group now reach a backend
    through this function, so the two cannot disagree about what "the package lowered it" means.

    ``invoke`` is the runner (default :func:`oot_runner.run_entrypoint`). An analysis worker runs a
    submission inside a host-created sandbox and must keep doing so; the SEQUENCE is not its business,
    so it injects the invocation rather than reimplementing the walk.

    Which commands produce the buffer and the artifact is
    :func:`oot_runner.analysis_emission_entrypoints` -- the package's own declaration, read once,
    here. It was a second inline feature-detection in the model route.

    ``overlap`` runs ``lower_interface_to_target`` and the buffer command at the same time: both read
    only the parsed interface and neither reads the other's output, so a caller with many groups to
    ask (a whole model) pays the slower of the two rather than their sum. The verdict is unchanged --
    the target plane is still judged first, and a failure there is reported as before.

    ``memo`` (a dict the caller owns for ONE package) records each accepted lowering by the interface's
    bytes: a whole model asks the same interface for many groups (SmolVLA: 27 distinct for 1,551), and
    re-reading the package's recorded replies -- up to 160 MB of target IR a reply -- for every one of
    them was most of a statement. A hit writes the same input and command buffer into ``generated`` and
    returns the recorded buffer (a copy) and artifact; a refusal is never recorded, so it is re-derived.

    An original ``target_configuration`` selection requires the package's explicit
    versioned target-IR consumer. That command receives the actual selected IR,
    returning both command buffer and final artifact; legacy independent emission
    is never substituted. This route disables memoization and overlapping calls.

    Explicit ``shared_pass_requirement`` enforces the selected compiler interface
    contract before invoking the package and across command boundaries. It does
    not interpret arbitrary emitted operations or qualify claimed capabilities.

    Raises :class:`CertFailure` on any plane failure and :class:`BackendDeclined` on a stated decline.
    """
    import contextlib
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from functools import partial

    from .package_runtime import (
        BackendDeclined,
        CertFailure,
        analysis_emission_entrypoints,
        run_entrypoint,
    )
    from .shared_pass_context import selected_shared_pass_requirement

    shared_pass_requirement = selected_shared_pass_requirement(shared_pass_requirement)
    pass_contract = None
    if shared_pass_requirement is not None:
        import copy

        from .shared_pass_contract import validate_shared_pass_contract

        shared_pass_requirement = copy.deepcopy(shared_pass_requirement)
        pass_contract = validate_shared_pass_contract(pkg.manifest, requirement=shared_pass_requirement)
        pass_commands = copy.deepcopy(pkg.manifest["commands"])
        # Each invocation rechecks the selected declarations; a legacy memo hit
        # must not bypass these checks. Declared surfaces still need independent
        # changed-IR consumption checks, not just a successful command invocation.
        overlap, memo = False, None

    if target_configuration is not None and target_schedule is not None:
        raise ValueError("select one original target configuration or schedule route")
    selected_target = (
        _TargetConfigurationInvocation(pkg, target_configuration)
        if target_configuration is not None
        else _TargetScheduleInvocation(pkg, target_schedule)
        if target_schedule is not None
        else None
    )
    # V2 ordinary emission consumes the actual lowered target even when no
    # original host-selected target transform is requested. This is transport,
    # not proof of a declared optimization or consumer semantic equivalence.
    identity_target = (
        pass_contract is not None
        and shared_pass_requirement["schema"] == "merlin.shared_pass_requirement.v2"
        and selected_target is None
    )
    routed_target = selected_target is not None or identity_target
    identity_files = {}

    def verify_identity_target():
        identities = set()
        for pin in identity_files.values():
            if _configuration_file(pin["path"]) != pin:
                raise ValueError("shared pass target input or consumed output changed during emission")
            info = Path(pin["path"]).stat()
            identity = info.st_dev, info.st_ino
            if identity in identities:
                raise ValueError("shared pass target artifacts must not alias")
            identities.add(identity)

    # An exact original runtime may execute this complete body in a fresh sealed
    # child. The OUTER ordinary observer still owns the live source/product call.
    # Explicit runners and alternate target/memo/overlap protocols remain local.
    if (
        invoke is None
        and selected_target is None
        and contract is None
        and memo is None
        and not overlap
        and shared_pass_requirement is None
    ):
        from .package_runtime import active_package_executor

        delegate = getattr(active_package_executor(), "process_lower_interface_v1", None)
        if callable(delegate):
            result = delegate(pkg, interface, generated, timeout=timeout, artifact_name=artifact_name)
            if result is not NotImplemented:
                return result
    if routed_target:
        overlap, memo = False, None
    generated = Path(generated)
    if routed_target:
        reserved = {
            "input.interface.mlir",
            "lowered.target.mlir",
            "selected.target.mlir",
            "command_buffer.json",
            "target_configuration.json",
            "target_schedule.json",
        }
        if identity_target:
            reserved.add("shared_pass_target.json")
        if Path(artifact_name).name != artifact_name or artifact_name in reserved or artifact_name in ("", ".", ".."):
            raise ValueError("target configuration artifact name overlaps its retained inputs or receipt")
        if any(parent.is_symlink() for parent in (generated, *generated.parents)):
            raise ValueError("target configuration requires a direct private invocation directory")
        if any((generated / name).exists() or (generated / name).is_symlink() for name in (*reserved, artifact_name)):
            raise ValueError("target configuration requires fresh retained invocation artifacts")
    generated.mkdir(parents=True, exist_ok=True)
    invoke = invoke or partial(run_entrypoint, invocation_directory=generated)
    if pass_contract is not None:
        pass_invoke = invoke

        def require_pass_contract():
            if (
                validate_shared_pass_contract(pkg.manifest, requirement=shared_pass_requirement) != pass_contract
                or pkg.manifest.get("commands") != pass_commands
            ):
                raise ValueError("shared pass compiler contract changed during lowering")

        def invoke(*args, **kwargs):
            require_pass_contract()
            result = pass_invoke(*args, **kwargs)
            require_pass_contract()
            return result

    inp = generated / "input.interface.mlir"
    interface_text = Path(interface).read_text(encoding="utf-8")
    inp.write_text(interface_text, encoding="utf-8")
    if routed_target:
        if selected_target is not None:
            selected_target.remember("interface_source", interface)
            selected_target.remember("interface_snapshot", inp)
        else:
            identity_files["interface_source"] = _configuration_file(interface)
            identity_files["interface_snapshot"] = _configuration_file(inp)
        original_invoke = invoke

        def verify_target_input():
            if selected_target is not None:
                selected_target.verify()
            else:
                verify_identity_target()

        def invoke(*args, **kwargs):
            verify_target_input()
            result = original_invoke(*args, **kwargs)
            verify_target_input()
            return result

    memo_key = None
    if memo is not None:
        import copy
        import hashlib

        # Keyed by what decides the answer -- the contract and the interface's bytes -- never by where a
        # caller files the artifact (``artifact_name`` is per group), or no second group would ever hit.
        memo_key = (str(contract), hashlib.sha256(interface_text.encode("utf-8")).hexdigest())
        recorded = memo.get(memo_key)
        if recorded is not None:
            cb_text, cb_recorded, artifact_recorded = recorded
            (generated / "command_buffer.json").write_text(cb_text, encoding="utf-8")
            (generated / artifact_name).write_text(artifact_recorded, encoding="utf-8")
            return copy.deepcopy(cb_recorded), artifact_recorded

    p = invoke(pkg, "parse", inp, timeout=timeout)
    if p.returncode != 0:
        raise CertFailure("parse", _cat("TOOL_CRASH"), f"parse rc={p.returncode}: {_stderr_excerpt(p.stderr)}")

    _bundled = routed_target or analysis_emission_entrypoints(pkg) == ("emit_analysis_bundle",)
    _buffer_cmd = (
        "emit_target_bundle" if routed_target else "emit_analysis_bundle" if _bundled else "emit_command_buffer"
    )
    cb_path = generated / "command_buffer.json"
    early = None
    # Retain the original overlap, but join its worker on every exit before the
    # caller's package/resource scopes can release the invocation workspace.
    with ThreadPoolExecutor(max_workers=1) if overlap else contextlib.nullcontext() as pool:
        if overlap:
            early = pool.submit(copy_context().run, invoke, pkg, _buffer_cmd, inp, cb_path, timeout=timeout)
        p = invoke(pkg, "lower_interface_to_target", inp, timeout=timeout)
    if p.returncode != 0 or not p.stdout.strip():
        if early is not None:
            with contextlib.suppress(Exception):
                early.result()
        raise CertFailure(
            "interface_to_target",
            _cat("ELABORATION_ERROR"),
            f"lower_interface_to_target rc={p.returncode}: {_stderr_excerpt(p.stderr)}",
        )
    if routed_target and (
        (generated / "lowered.target.mlir").exists() or (generated / "lowered.target.mlir").is_symlink()
    ):
        raise ValueError("shared pass target requires fresh host-owned output paths")
    (generated / "lowered.target.mlir").write_text(p.stdout, encoding="utf-8")
    buffer_input = inp
    if selected_target is not None:
        buffer_input = generated / "selected.target.mlir"
        selected_target.transform(generated / "lowered.target.mlir", buffer_input)
    elif identity_target:
        original_target = generated / "lowered.target.mlir"
        identity_files["original_target"] = _configuration_file(original_target)
        buffer_input = generated / "selected.target.mlir"
        if buffer_input.exists() or buffer_input.is_symlink():
            raise ValueError("shared pass target requires fresh host-owned output paths")
        buffer_input.write_bytes(original_target.read_bytes())
        identity_files["selected_target"] = _configuration_file(buffer_input)
        if identity_files["original_target"]["sha256"] != identity_files["selected_target"]["sha256"]:
            raise ValueError("shared pass identity target copy changed bytes")
        verify_identity_target()

    # ONE PROCESS FOR BOTH ARTIFACTS WHEN THE PACKAGE DECLARES IT. A whole model is one capsule per
    # group, so the per-group cost is paid once per layer; asking twice for what one invocation can
    # return doubles the wall time of every round's gate. A package that declares no bundle gets the
    # two-command protocol it always got.
    p = early.result() if early is not None else invoke(pkg, _buffer_cmd, buffer_input, cb_path, timeout=timeout)
    _artifact = p.stdout if _bundled else ""
    if p.returncode != 0:
        raise CertFailure(
            "target_to_command_buffer",
            _cat("STRUCTURAL_INVARIANT_VIOLATION"),
            f"{_buffer_cmd} rc={p.returncode}: {_stderr_excerpt(p.stderr)}",
        )
    if not cb_path.exists():
        # Exit 0 and no output file. Reporting this as "rc=0: <empty stderr>" tells the agent
        # nothing -- worse, rc=0 reads as success, so the message contradicts itself. One package
        # spent twelve rounds and 215 self-checks against exactly that blank string. The cause is
        # nearly always the manifest argv template: it omits {output_json}, so the tool prints the
        # buffer to stdout and the path the runner reads is never written. Say so, and name it.
        _argv = " ".join(pkg.manifest.get("commands", {}).get(_buffer_cmd, {}).get("argv", []) or ["<undeclared>"])
        _hint = (
            f"your manifest argv for {_buffer_cmd} does not reference {{output_json}}, so "
            "nothing is written to the path the runner reads"
            if "{output_json}" not in _argv
            else "the argv does reference {output_json}, so the tool exited before writing it"
        )
        raise CertFailure(
            "target_to_command_buffer",
            _cat("STRUCTURAL_INVARIANT_VIOLATION"),
            f"{_buffer_cmd} exited 0 but wrote no file at the output path it "
            f"was given ({cb_path.name}). Declared argv: {_argv} -- {_hint}. The "
            f"runner reads the FILE, never stdout. stderr: {_stderr_excerpt(p.stderr, 200)!r}",
        )
    if identity_target:
        identity_files["command_buffer"] = _configuration_file(cb_path)
    try:
        cb = json.loads(cb_path.read_text(encoding="utf-8"))
        schemas.validate_command_buffer(cb, contract=contract)
        validate_interface_tensor_dtypes(cb, inp.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, schemas.ContractViolation) as e:
        raise CertFailure(
            "command_buffer_schema", _cat("PROTOCOL_VIOLATION"), f"command_buffer.json invalid: {e}"
        ) from e
    unfenced = unfenced_memory_reads(cb)
    if unfenced:
        first = unfenced[0]
        raise CertFailure(
            "command_buffer_schema",
            _cat("PROTOCOL_VIOLATION"),
            f"{len(unfenced)} command(s) read a tensor an earlier command of the same buffer wrote with no "
            f"FENCE between them (first: command {first['reader_index']} {first['reader']} reads "
            f"{first['tensor']!r} written by command {first['writer_index']} {first['writer']}); the "
            "target's contract obliges must_fence_dram_read_after_write",
        )

    # AN EXPLICIT DECLINE, READ BEFORE ANYTHING IS RUN. A backend states here that it does not handle
    # this capsule; the alternative it used to have was to emit a program that writes nothing, which
    # reaches the grader as zeros and is scored as wrong arithmetic. Reading the declaration first means
    # no oracle is paid for a program the backend already said it did not write, and the round feedback
    # can name the shape instead of reporting a numeric mismatch that never happened.
    _declined = cb.get("declined")
    if _declined:
        if not isinstance(_declined, dict) or not str(_declined.get("reason") or "").strip():
            raise CertFailure(
                "command_buffer_schema",
                _cat("PROTOCOL_VIOLATION"),
                "command_buffer declares `declined` without a non-empty `reason`: a "
                "decline has to say WHAT it could not lower, or it is just a silent drop "
                "with extra steps",
            )
        raise BackendDeclined(str(_declined["reason"]), shape=_declined.get("shape"), op=_declined.get("op"))

    # the 4th entrypoint: emit the target's codegen artifact (RoCC LLVM / SIMT kernel / ...). The
    # resolver aliases the legacy name lower_target_to_llvm, so packages using either spelling work.
    # A bundling package already returned it on the same stdout that wrote the buffer.
    if not _bundled:
        p = invoke(pkg, "emit_target_artifact", inp, timeout=timeout)
        if p.returncode != 0 or not p.stdout.strip():
            raise CertFailure(
                "emit_target_artifact",
                _cat("ELABORATION_ERROR"),
                f"emit_target_artifact rc={p.returncode}: {_stderr_excerpt(p.stderr)}",
            )
        _artifact = p.stdout
    elif not _artifact.strip():
        raise CertFailure(
            "emit_target_artifact",
            _cat("ELABORATION_ERROR"),
            "emit_analysis_bundle wrote a command buffer and no target artifact on stdout",
        )
    if routed_target and ((generated / artifact_name).exists() or (generated / artifact_name).is_symlink()):
        raise ValueError("shared pass target requires fresh host-owned output paths")
    (generated / artifact_name).write_text(_artifact, encoding="utf-8")
    if identity_target:
        identity_files["target_artifact"] = _configuration_file(generated / artifact_name)
    from . import artifact_scale as _artifact_scale

    _too_long = _artifact_scale.refusal(_artifact)
    if _too_long:
        raise CertFailure("emit_target_artifact", _cat("STRUCTURAL_INVARIANT_VIOLATION"), _too_long)
    if selected_target is not None:
        selected_target.publish(generated, cb_path, generated / artifact_name)
    if pass_contract is not None:
        require_pass_contract()
    if identity_target:
        verify_identity_target()
        receipt = generated / "shared_pass_target.json"
        if receipt.exists() or receipt.is_symlink():
            raise ValueError("shared pass target requires a fresh host-owned receipt")
        payload = (
            json.dumps(
                {
                    "schema": "merlin.shared_pass_target_transport.v1",
                    "requirement": shared_pass_requirement,
                    "consumer": pass_contract["target_consumer"],
                    "files": identity_files,
                    "owner_sha256": _configuration_file(Path(__file__).resolve())["sha256"],
                    "scope": "byte-identical target selection and invocation custody; semantic equivalence unproved",
                },
                sort_keys=True,
                allow_nan=False,
                indent=2,
            )
            + "\n"
        )
        with receipt.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        verify_identity_target()
    if memo_key is not None:
        import copy

        memo[memo_key] = (cb_path.read_text(encoding="utf-8"), copy.deepcopy(cb), _artifact)
    return cb, _artifact


#: Per-capsule result fields recording which execution lane and cohort a verdict rests on.
LANE_FIELDS = ("lane", "executed_instructions", "cohort", "scored")

_SPEC_DEVICE_SCHEMA = "merlin.spec_qualified_device.v1"
_SPEC_DEVICE_BINDINGS = (
    "case_sha256",
    "source_sha256",
    "software_spec_sha256",
    "host_capabilities_sha256",
    "catalog_sha256",
    "target_ir_sha256",
    "object_sha256",
    "elf_sha256",
    "trace_sha256",
)
_SPEC_DEVICE_CHECKS = (
    "private_answers",
    "selected_policy",
    "admission",
    "source",
    "schedule",
    "partial_sums",
    "raw_i32",
    "ordered_f32",
    "full_call",
    "device_binding",
)
_EXECUTION_IDENTITY = ("case_sha256", "source_sha256", "elf_sha256", "trace_sha256")


def _sha256_identity(value) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def spec_qualified_device_entry(result: dict) -> bool:
    """Recognize a supported receipt on an already trusted, graded result.

    This is a metadata join, not a proof verifier for arbitrary JSON. The private
    evaluator issues both the receipt and execution identity after independently
    checking the actual candidate, references and execution. Candidate claims
    cannot supply either field at that boundary.
    """
    count = result.get("executed_instructions")
    if result.get("status") != "pass" or result.get("lane") != "device" or type(count) is not int or count <= 0:
        return False
    receipt = result.get("spec_qualified_device")
    identity = result.get("full_call_execution_identity")
    if not isinstance(receipt, dict) or not isinstance(identity, dict):
        return False
    if set(receipt) != {"schema", "status", "policy", "scope", "reasons", "bindings", "checks"}:
        return False
    if (
        receipt["schema"] != _SPEC_DEVICE_SCHEMA
        or receipt["status"] != "qualified"
        or receipt["policy"] != "spec_int8"
        or receipt["scope"] != "selected_software_spec"
        or type(receipt["reasons"]) is not list
        or receipt["reasons"]
    ):
        return False
    bindings, checks = receipt["bindings"], receipt["checks"]
    if not isinstance(bindings, dict) or set(bindings) != set(_SPEC_DEVICE_BINDINGS):
        return False
    if not all(_sha256_identity(value) for value in bindings.values()):
        return False
    if not isinstance(checks, dict) or set(checks) != set(_SPEC_DEVICE_CHECKS):
        return False
    if not all(value is True for value in checks.values()):
        return False
    return set(identity) == set(_EXECUTION_IDENTITY) and all(
        _sha256_identity(identity[key]) and identity[key] == bindings[key] for key in _EXECUTION_IDENTITY
    )


def score_lanes(graded: list[dict], score: dict) -> list[dict]:
    """Split unscored host guards from scored rows and record lane evidence in ``score``.

    A row marked ``scored: False`` is a host guard: it must pass on the host lane for the suite
    to pass (:func:`host_guards_pass`), but never counts toward the scored capsule total. A device
    lane count requires executed instructions as evidence, never the lane label alone.
    """
    guards = [r for r in graded if r.get("scored") is False]
    score["host_guard_total"] = len(guards)
    score["host_guard_pass"] = sum(r["status"] == "pass" and r.get("lane") == "host" for r in guards)
    scored = [r for r in graded if r.get("scored") is not False]
    device = [r for r in scored if r.get("lane") == "device" and r.get("executed_instructions", 0) > 0]
    score["device_lane_scored_pass"] = sum(r["status"] == "pass" for r in device)
    score["device_evidence_count"] = len(device)
    score["spec_qualified_device_pass"] = sum(spec_qualified_device_entry(r) for r in device)
    score["device_unqualified_pass"] = score["device_lane_scored_pass"] - score["spec_qualified_device_pass"]
    score["host_lane_scored_pass"] = sum(r["status"] == "pass" and r.get("lane") == "host" for r in scored)
    return scored


def is_unscored_host_guard(capsule: dict | None) -> bool:
    """Whether a capsule declares itself an unscored host guard (see :func:`score_lanes`).

    A host guard stays on the host by design: it never counts toward the scored total and must pass
    on the host lane. It grades no accelerator work and owns its own host grading. Read from the
    capsule's own declaration, never its name.
    """
    return (
        isinstance(capsule, dict)
        and capsule.get("scored") is False
        and capsule.get("cohort") == "guard"
        and (capsule.get("semantic") or {}).get("must_accelerate") is not True
    )


def host_guards_pass(score: dict) -> bool:
    """Every host guard recorded by :func:`score_lanes` passed on the host lane."""
    return score["host_guard_pass"] == score["host_guard_total"]


def lane_entry_fields(result: dict) -> dict:
    """The lane/cohort qualifiers a roll-up entry must carry with its verdict."""
    fields = {key: result[key] for key in LANE_FIELDS if key in result}
    receipt = result.get("spec_qualified_device")
    if isinstance(receipt, dict):
        qualified = spec_qualified_device_entry(result)
        policy = receipt.get("policy")
        safe_policy = (
            policy if type(policy) is str and policy in {"spec_int8", "int8_w8a8", "fp32", "original_host"} else None
        )
        fields["spec_qualified_device"] = {
            "schema": _SPEC_DEVICE_SCHEMA,
            "status": "qualified" if qualified else "unqualified",
            "policy": safe_policy,
            "scope": "selected_software_spec",
            "reasons": []
            if qualified
            else [
                "qualification_unavailable"
                if receipt.get("status") == "unqualified"
                else "invalid_qualification_receipt"
            ],
        }
        for key, allowed in (("bindings", _SPEC_DEVICE_BINDINGS), ("checks", _SPEC_DEVICE_CHECKS)):
            block = receipt.get(key)
            if isinstance(block, dict):
                fields["spec_qualified_device"][key] = {
                    name: value
                    for name, value in block.items()
                    if name in allowed and (_sha256_identity(value) if key == "bindings" else type(value) is bool)
                }
    identity = result.get("full_call_execution_identity")
    if isinstance(identity, dict):
        fields["full_call_execution_identity"] = {
            key: value for key, value in identity.items() if key in _EXECUTION_IDENTITY and _sha256_identity(value)
        }
    return fields


def readback_kw(readback_policy) -> dict:
    """Forward a selected readback policy only; an absent one keeps the callee's own default."""
    return {} if readback_policy is None else {"readback_policy": readback_policy}
