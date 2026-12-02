"""Staged-capture application compilation behind the existing native CLI."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from merlin.compile.c_parameters import bind_application_parameters, parameter_source_identity
from merlin.compile.semantic_application import compile_semantic_application, verify_semantic_application
from merlin.frontends.compile_inputs import load_compile_inputs, load_lifted_argument_bytes
from merlin.semantic_compiler.constant_math_backend import MathUnavailable
from merlin.semantic_compiler.linalg_bridge import translate_linalg_text
from merlin.semantic_compiler.source_preparation import preparation_counts, prepare_source
from merlin.semantic_compiler.target_binding import NativeCompilationError
from merlin.targetgen.native_input_specialization import load_input_schedule, load_input_specialization


def _source(args, binding, target_identity):
    if (
        not args.compile_inputs
        or args.mode != "diagnostic"
        or args.linalg_entry
        or args.physical_layouts
        or args.diagnostic_region
        or args.diagnostic_graph_policy
        or args.diagnostic_tile_index is not None
        or args.whole_contraction
        or args.row_softmax_tile_index is not None
        or args.ordered_k_tile is not None
        or args.ordered_m_tile is not None
        or args.ordered_n_tile is not None
        or args.outer_tile_index is not None
    ):
        raise ValueError("application compilation requires staged inputs, diagnostic mode and no region overrides")
    factory = getattr(binding, "application_adapter", None)
    if factory is None:
        raise NativeCompilationError("unsupported_semantics", "selected support has no semantic application adapter")
    directory = Path(args.compile_inputs)
    staged = load_compile_inputs(directory)
    adapter = factory(staged.precision_policy, original_source_sha256=staged.original_source_sha256)
    already_quantized = getattr(args, "already_quantized", False)
    declared = bool((staged.precision_policy or {}).get("already_quantized"))
    if already_quantized != declared:
        raise ValueError("already-quantized application flag and source-bound precision policy must agree")
    source_translators = None
    if already_quantized:
        source_translators = getattr(adapter, "source_operation_translators", None)
        if callable(source_translators):
            source_translators = source_translators()
        if (
            not isinstance(source_translators, dict)
            or not source_translators
            or any(
                not isinstance(name, str) or not callable(translator) for name, translator in source_translators.items()
            )
        ):
            raise NativeCompilationError(
                "unsupported_semantics", "selected support has no already-quantized source translators"
            )
    state_path = getattr(args, "application_state", None)
    declaration = None
    if state_path:
        from merlin.compile.application_state import StateDeclaration

        declaration = StateDeclaration.from_record(json.loads(Path(state_path).read_text()), staged)
    elif any(item["kind"] == "buffer" for item in staged.argument_bindings):
        raise NativeCompilationError(
            "unsupported_semantics", "application needs an explicit state interface for lifted buffers"
        )
    parameter_mode = getattr(args, "application_parameters", "embedded")
    external = parameter_mode in ("external", "external-reachable")
    reachable = parameter_mode == "external-reachable"
    parameters = load_lifted_argument_bytes(
        directory,
        staged,
        **({"kinds": ("constant", "buffer"), "max_bytes": 64 * 1024 * 1024} if external else {}),
    )
    state_arguments = {port.argument_index for port in declaration.ports} if declaration else set()
    selected = getattr(args, "application_input_specialization", None) or ()
    specializations = tuple(
        sorted((load_input_specialization(path, staged) for path in selected), key=lambda row: row[0])
    )
    scheduled = tuple(
        sorted(
            (load_input_schedule(path, staged) for path in getattr(args, "application_input_schedule", None) or ()),
            key=lambda row: row[0],
        )
    )
    if len({row[0] for row in (*specializations, *scheduled)}) != len(specializations) + len(scheduled) or any(
        row[0] in parameters or row[0] in state_arguments for row in (*specializations, *scheduled)
    ):
        raise NativeCompilationError("unsupported_semantics", "selected input overlaps lifted parameters or state")
    argument_constants = {index: payload for index, payload in parameters.items() if index not in state_arguments}
    argument_constants.update((index, value) for index, value, _ in specializations)
    source = translate_linalg_text(
        staged.program,
        entry=staged.entry,
        target_identity=target_identity,
        lowering_policy=args.mode,
        argument_constants=argument_constants,
        source_operation_translators=source_translators,
    ).request
    state = None
    if external:
        source = replace(source, source_identity=parameter_source_identity(source.source_identity, staged))
    if reachable:
        source = replace(
            source, source_identity=sha256((source.source_identity + ":reachable-parameters").encode()).hexdigest()
        )
    if specializations:
        source = replace(
            source,
            source_identity=sha256(
                (source.source_identity + ":specialization:" + ":".join(row[2] for row in specializations)).encode()
            ).hexdigest(),
        )
    if scheduled:
        source = replace(
            source,
            source_identity=sha256(
                (source.source_identity + ":schedule:" + ":".join(row[2] for row in scheduled)).encode()
            ).hexdigest(),
        )
    session_part = getattr(args, "application_session_part", None)
    session_inputs = tuple(sorted(getattr(args, "application_session_invariant", None) or ()))
    if bool(session_part) != bool(session_inputs):
        raise NativeCompilationError(
            "unsupported_semantics", "session hoisting needs both invariant inputs and a selected part"
        )
    if session_part:
        source = replace(
            source,
            source_identity=sha256(
                (source.source_identity + ":session:" + session_part + ":" + ",".join(session_inputs)).encode()
            ).hexdigest(),
        )
    if declaration is not None:
        source = replace(
            source,
            source_identity=sha256(
                (source.source_identity + ":state:" + declaration.compilation_identity(parameters)).encode()
            ).hexdigest(),
        )
    try:
        source, folding = prepare_source(
            source,
            constant_math_policy=(staged.precision_policy or {}).get("source_constant_math"),
            removable_inputs=tuple(
                f"arg{index}" for index, row in enumerate(staged.argument_bindings) if row["kind"] == "param"
            )
            if reachable
            else (),
            input_schedules=tuple((f"arg{index}", values) for index, values, _ in scheduled),
            layout_rules=getattr(adapter, "layout_propagation_rules", None),
            representation_rules=getattr(adapter, "representation_rules", None),
            value_rules=getattr(adapter, "value_numbering_rules", None),
            session_invariant_inputs=session_inputs,
            session_part=session_part,
        )
    except MathUnavailable as error:
        raise NativeCompilationError(error.status, str(error)) from error
    if folding.get("limits"):
        raise NativeCompilationError("resource_limit", json.dumps(folding["limits"], sort_keys=True))
    if declaration is not None:
        state = declaration.bind(source, parameters)
    model_parameters = (
        bind_application_parameters(directory, staged, source, reachable_only=reachable) if external else None
    )
    return staged, source, adapter, state, folding, model_parameters


def compile_application_report(args, *, binding, snapshot, limits, write_status):
    if args.abi != "auto" or args.application_memory_bytes is None or args.application_memory_bytes <= 0:
        raise ValueError("application compilation needs --abi auto and an explicit application memory byte budget")
    staged, source, adapter, state, folding, parameters = _source(args, binding, snapshot.profile.target_identity)
    output = Path(args.out)
    if output.exists() or output.is_symlink():
        raise ValueError("application compilation requires a fresh output directory")
    if args.status_file and Path(args.status_file).resolve().is_relative_to(output.resolve()):
        raise ValueError("application status must be outside the compilation")
    materialization_stats = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="native-application-", dir=output.parent) as temporary:
        destination = Path(temporary) / "application"
        try:
            manifest = compile_semantic_application(
                source,
                adapter=adapter,
                snapshot=snapshot,
                target_source=Path(args.target_source),
                destination=destination,
                limits=limits,
                name=args.application_name,
                capacity=args.application_memory_bytes,
                state=state,
                source_folding=folding,
                parameters=parameters,
                reuse_materializations=(
                    getattr(args, "materialization_cache", False)
                    and not getattr(args, "no_materialization_cache", False)
                ),
                reuse_region_materializations=(
                    getattr(args, "region_materialization_cache", False)
                    and not getattr(args, "no_materialization_cache", False)
                ),
                emit_region_loop=getattr(args, "application_region_loop", False),
                deterministic_receipts=getattr(args, "deterministic_receipts", False),
                materialization_stats=materialization_stats,
            )
            _, current, _, current_state, current_folding, current_parameters = _source(
                args, binding, snapshot.profile.target_identity
            )
            if (
                current.digest() != source.digest()
                or current_state != state
                or current_folding != folding
                or current_parameters != parameters
            ):
                raise ValueError("staged application inputs changed during compilation")
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, UnicodeError) as error:
            if destination.exists():
                destination.rename(output)
                (output / "manifest.json").write_text(
                    json.dumps(
                        {
                            "schema": "merlin.semantic_application_failure.v1",
                            "status": getattr(error, "status", "compile_error"),
                            "engine": args.engine,
                            "request_digest": source.digest(),
                            "target_identity": source.target_identity,
                            "source_identity": staged.program_sha256,
                            "reason": str(error),
                            "diagnostics_only": True,
                        },
                        sort_keys=True,
                        indent=2,
                    )
                    + "\n"
                )
            raise
        destination.rename(output)
    report = {
        "schema": "merlin.native_compilation_status.v1",
        "status": "emitted",
        "engine": args.engine,
        "support": args.support,
        "out": str(output),
        "artifact_kind": "program_set",
        "request_digest": source.digest(),
        "target_identity": source.target_identity,
        "source_identity": staged.program_sha256,
        "source_kind": "staged_semantic_application",
        "program_count": len(manifest["segments"]),
        "region_count": len(manifest["regions"]),
        "application_interface": manifest["application_interface"],
        "execution": "not_run",
        **preparation_counts(folding),
        "qualification": "diagnostic_precision_change",
        "materialization_cache": materialization_stats,
    }
    if args.status_file:
        write_status(Path(args.status_file), report)
    return report


def verify_application_command(args, write_status):
    from merlin.semantic_compiler.snapshot import open_native_snapshot
    from merlin.semantic_compiler.target_binding import load_native_target_binding

    artifact, output = Path(args.artifact), Path(args.out)
    safe_status = not (
        output.resolve().is_relative_to(artifact.resolve())
        or output.resolve().is_relative_to(Path(args.snapshot).resolve())
    )
    try:
        if not safe_status or not args.support:
            raise ValueError("application verification needs support and an external status file")
        binding = load_native_target_binding(args.support)
        snapshot = open_native_snapshot(Path(args.snapshot))
        if snapshot.profile.digest() != binding.profile().digest():
            raise ValueError("application snapshot differs from selected support profile")
        _, source, adapter, state, folding, parameters = _source(args, binding, snapshot.profile.target_identity)
        materialization_stats = {}
        report = verify_semantic_application(
            source,
            adapter=adapter,
            snapshot=snapshot,
            target_source=Path(args.target_source),
            artifact=artifact,
            reuse_materializations=False,
            materialization_stats=materialization_stats,
            state=state,
            source_folding=folding,
            parameters=parameters,
        )
        report.update(
            status="verified_artifacts",
            engine=args.engine,
            scope="application_source_and_emitted_C_identity",
            materialization_cache=materialization_stats,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, UnicodeError) as error:
        report = {"status": getattr(error, "status", "compile_error"), "engine": args.engine, "reason": str(error)}
    if safe_status:
        write_status(output, report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "verified_artifacts" else 2
