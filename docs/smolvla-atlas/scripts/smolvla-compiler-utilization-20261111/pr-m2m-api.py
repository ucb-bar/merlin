"""Public conversion API: PyTorch / torchAO model -> MLIR (linalg-on-tensors).

`convert()` is the one call most users want. It runs the torch-mlir bridge
(torch-mlir primary path, decomposition-based FXImporter fallback) and returns
the MLIR text plus diagnostics about which path was taken and what coverage was
needed.

The self-updating coverage loop lives under `m2m.capture.unsupported`;
`coverage_report()` surfaces it for a given model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from m2m.capture.external_quantization import ExternalQuantizationConfig, manifest_digest, validate_manifest
from m2m.capture.torch_mlir_bridge import bridge_fx_graph, module_to_text
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization
from xdsl.dialects.builtin import ModuleOp


@dataclass
class ConversionResult:
    """Outcome of converting a model to MLIR.

    Attributes:
        mlir_text: the emitted MLIR (linalg-on-tensors by default).
        module: the parsed xDSL ModuleOp, or None on failure.
        path_taken: "torch_mlir" | "fx_importer" | "failed".
        output_type: the MLIR output dialect requested.
        diagnostics: human-readable diagnostic strings from the bridge.
    """

    mlir_text: str = ""
    module: ModuleOp | None = None
    path_taken: str = "failed"
    output_type: str = "linalg-on-tensors"
    frontend: str = "torch"
    diagnostics: list[str] = field(default_factory=list)
    capture_trace: dict[str, Any] | None = None
    exported_program: Any | None = field(default=None, repr=False)
    quantization_manifest: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        # The MLIR text is the deliverable; the xDSL ModuleOp is best-effort.
        return bool(self.mlir_text) and self.path_taken != "failed"


def convert(
    model: Any,
    example_inputs: tuple[Any, ...],
    *,
    output_type: str = "linalg-on-tensors",
    quantization: QuantizationConfig | ExternalQuantizationConfig | None = None,
    func_name: str = "forward",
    allow_fallback: bool = True,
    decompose: bool = True,
    backend: str = "auto",
    level: str = "linalg-on-tensors",
    preserve_qdq: bool = True,
    fully_standard: bool = False,
    weights_path: str | None = None,
    quantization_preapplied: bool = False,
    calibration_inputs: Any | None = None,
    capture_trace: bool = False,
    original_frontend_snapshot: dict[str, Any] | None = None,
    normalize: Callable[[ModuleOp, dict[str, Any] | None], ModuleOp] | None = None,
) -> ConversionResult:
    """Convert a PyTorch model to MLIR.

    Args:
        model: a torch.nn.Module (or an ExportedProgram, which torch-mlir accepts).
        example_inputs: tuple of example tensors the artifact will be called with.
        output_type: torch-mlir output dialect. "linalg-on-tensors" is the default
            and the level merlin ingests. Pass "torch" for the raw Torch dialect.
        quantization: optional torchAO QuantizationConfig applied before export, so
            quantization is captured end-to-end.
        func_name: name of the public func in the emitted MLIR.
        allow_fallback: fall back to the decomposition-based FXImporter when
            torch-mlir is unavailable or fails (default True).
        backend: "auto" (try torch-mlir, then FXImporter), "torch_mlir" (torch-mlir
            only, no fallback), or "fx_importer" (skip torch-mlir entirely). Use
            "fx_importer" for models whose torch-mlir lowering OOMs (e.g. the
            vision-heavy VLAs) -- an OOM SIGKILL can't be caught for fallback.
        quantization_preapplied: the supplied model already contains the named
            quantization. Keep its provenance without applying the transform twice.
        capture_trace: record static source graphs, typed edges and exact final
            MLIR correspondence. FXImporter is initially the qualified path.
        original_frontend_snapshot: optional pre-quantization snapshot captured
            before an external quantizer mutates the model. An unavailable
            snapshot is preserved as unknown, never replaced by a quantized graph.
        normalize: optional provider transform called once with the imported module
            and validated external manifest, before text and trace finalization.
            Requires capture_trace=True and a PyTorch frontend.
    """
    if normalize is not None and not capture_trace:
        raise ValueError("normalize requires capture_trace=True")
    if normalize is not None and not callable(normalize):
        raise TypeError("normalize must be callable")
    if quantization_preapplied and quantization is None:
        raise ValueError("quantization_preapplied requires a quantization config")
    if backend == "torch_mlir":
        allow_fallback = False

    # Frontend dispatch: a .gguf path -> GGUF frontend (graph reconstructed from GGUF metadata);
    # torch nn.Module / ExportedProgram -> torch path; any other callable -> jax path (StableHLO).
    from pathlib import Path as _Path

    import torch

    if isinstance(model, (str, _Path)) and str(model).endswith(".gguf"):
        if normalize is not None:
            raise ValueError("normalize requires the PyTorch frontend")
        from m2m.frontends.gguf import convert_gguf

        return convert_gguf(model, example_inputs, level=level)

    _is_torch = isinstance(model, torch.nn.Module) or type(model).__name__ == "ExportedProgram"
    if not _is_torch:
        if normalize is not None:
            raise ValueError("normalize requires the PyTorch frontend")
        try:
            import jax  # noqa: F401
            from m2m.frontends.jax import convert_jax

            return convert_jax(model, example_inputs)
        except ImportError:
            pass  # no jax; fall through and let the torch path try (will error clearly)
    trace_graphs: dict[str, Any] = {}
    if capture_trace:
        from m2m.capture.trace import capture_frontend_snapshot

        if original_frontend_snapshot is not None:
            trace_graphs["original"] = original_frontend_snapshot
        elif quantization_preapplied:
            trace_graphs["original"] = {
                "schema": "m2m.frontend_graph.v1",
                "stage": "original",
                "status": "unavailable",
                "reason": "quantization was preapplied without an original graph",
                "call_count": None,
            }
        elif quantization is not None:
            trace_graphs["original"] = capture_frontend_snapshot(model, example_inputs)
    if quantization is not None and not quantization_preapplied:
        # Quantized (tensor-subclass) weights are swapped by .to()/.eval() during
        # capture; disable swap-on-conversion process-wide so capture uses copy
        # semantics and doesn't trip the weakref guard.
        import torch

        try:
            torch.__future__.set_swap_module_params_on_conversion(False)
        except Exception:  # noqa: BLE001
            pass
        model = apply_quantization(
            model,
            quantization,
            example_inputs=tuple(example_inputs),
            calibration_inputs=calibration_inputs,
            original_frontend_snapshot=trace_graphs.get("original") if capture_trace else None,
        )

    # Decompose-first: capture an ExportedProgram and run decompositions so
    # composite ops torch-mlir can't legalize (e.g. aten.diff) are lowered
    # away before torch-mlir sees them. Falls back to letting the bridge
    # re-export the module if capture fails.
    exported_program = None
    if capture_trace:
        # A traced conversion lowers exactly this export. Failed capture is not
        # hidden by the bridge exporting a different program on a second attempt.
        from m2m.capture.torch_export import _prepare_exported_program, capture_model
        from m2m.capture.trace import attach_original_identity, finalize_trace, snapshot_exported_program
        from m2m.ir.torchmlir_decomps import inline_set_grad_hops, torch_mlir_gap_decompositions

        try:
            raw = (
                model
                if hasattr(model, "graph_signature") and hasattr(model, "graph_module")
                else capture_model(model, tuple(example_inputs))
            )
            if "original" not in trace_graphs:
                trace_graphs["original"] = snapshot_exported_program(raw, stage="original")
            actual = snapshot_exported_program(raw, stage="quantized")
            attach_original_identity(raw, trace_graphs["original"], actual)
            trace_graphs["quantized"] = snapshot_exported_program(raw, stage="quantized")
            # Inline captured higher-order regions while their inner FX nodes still
            # carry their own identities. Decomposition otherwise attributes every
            # operation in a region to its outer wrapper and loses the per-op proof.
            for _ in range(8):
                if not inline_set_grad_hops(raw.graph_module):
                    break
            if decompose:
                exported_program, _ = _prepare_exported_program(
                    raw,
                    run_default_decompositions=True,
                    export_decomposition_table=torch_mlir_gap_decompositions(),
                    capture_trace=True,
                    opaque_custom_ops=normalize is not None,
                )
            else:
                exported_program = raw
            for _ in range(8):
                if not inline_set_grad_hops(exported_program.graph_module):
                    break
            trace_graphs["prepared"] = snapshot_exported_program(exported_program, stage="prepared")
        except Exception as exc:  # Tracing remains diagnostic; no silent recapture.
            return ConversionResult(
                diagnostics=[f"traced frontend capture failed: {exc}"],
                capture_trace=finalize_trace(trace_graphs, "", path="failed"),
            )
    elif decompose:
        try:
            from m2m.capture.torch_export import capture_frontend_artifact
            from m2m.ir.torchmlir_decomps import inline_set_grad_hops, torch_mlir_gap_decompositions

            artifact = capture_frontend_artifact(
                model,
                tuple(example_inputs),
                export_decomposition_table=torch_mlir_gap_decompositions(),
            )
            exported_program = artifact.exported_program or artifact.original_exported_program
            # Inline torch.no_grad() HOPs (wrap_with_set_grad_enabled) so the FXImporter
            # sees a flat graph (torch 2.7.x quantized exports keep these; modern stacks
            # inline them). Cascades to resolve their downstream ops.
            if exported_program is not None:
                try:
                    for _ in range(8):  # bounded fixpoint (nested HOPs); guards against spin
                        if not inline_set_grad_hops(exported_program.graph_module):
                            break
                except Exception:  # noqa: BLE001 - non-fatal; importer handles residual
                    pass
        except Exception:  # noqa: BLE001 - bridge will re-export as a fallback
            exported_program = None

    # The high-level (structured) form is only produced by the FXImporter path -- torch-mlir
    # always emits standard linalg -- so requesting it forces the FXImporter backend.
    emit_named = level == "high-level"
    result = bridge_fx_graph(
        model,
        tuple(example_inputs),
        func_name=func_name,
        output_type=output_type,
        allow_fallback=allow_fallback,
        exported_program=exported_program,
        use_torch_mlir=(backend != "fx_importer" and not emit_named),
        emit_named_ops=emit_named,
        weights_path=weights_path,
        capture_trace=capture_trace,
        opaque_custom_ops=normalize is not None,
    )
    # Stamp the representation level so downstream/merlin knows which contract it received
    # (default portable standard form vs the opt-in structured high-level form).
    if result.module is not None:
        try:
            from xdsl.dialects.builtin import StringAttr

            result.module.attributes["prov.level"] = StringAttr(level)
        except Exception:  # noqa: BLE001
            pass

    # Record the quantization scheme on the module so the (fp8/int8) quantization
    # is captured in the IR even when fp8 element types render as f32 (xDSL has no
    # builtin Float8). Downstream targets read prov.quantization to recover the scheme.
    if quantization is not None and result.module is not None:
        try:
            from xdsl.dialects.builtin import StringAttr

            scheme = getattr(quantization, "scheme", None) or str(quantization)
            result.module.attributes["prov.quantization"] = StringAttr(str(scheme))
            per_module = getattr(quantization, "per_module", None)
            if per_module:
                # serialize the mixed-precision map as "pattern=scheme;pattern=scheme"
                mixed = ";".join(f"{k}={v}" for k, v in per_module.items())
                result.module.attributes["prov.quantization_mixed"] = StringAttr(mixed)
        except Exception:  # noqa: BLE001
            pass

    external_manifest = None
    if isinstance(quantization, ExternalQuantizationConfig):
        # This is a selected input boundary. A missing or altered manifest is an
        # error, including for a caller-supplied prequantized model.
        manifest = getattr(model, "_m2m_external_quantization_manifest", None)
        validate_manifest(manifest, quantization)
        if result.module is None:
            raise ValueError("external quantization requires a parsed MLIR module")
        from xdsl.dialects.builtin import StringAttr

        external_manifest = manifest
        result.module.attributes["prov.quantization_manifest_sha256"] = StringAttr(manifest_digest(manifest))

    # Preserve QDQ: fold the implicit weight-dequant (dtype_cast -> mul scale) into an
    # explicit quant_ext.dequantize op so the quantization is first-class/matchable. Only
    # meaningful for the FXImporter path (we have a module) and when quantizing. Verify-
    # guarded inside fuse_qdq -> never regresses the portable output.
    import os as _os

    def _qcount(tag):
        if _os.environ.get("M2M_DEBUG_QINNER") and result.module is not None:
            from m2m.capture.torch_mlir_bridge import module_to_text as _mt

            try:
                n = _mt(result.module).count("prov.quant_inner")
            except Exception:  # noqa: BLE001
                n = -1
            print(f"[qinner-api] {tag}: prov.quant_inner={n}", flush=True)

    # Propagate quant-inner tags from the (elided, uninitialized) torchao subclass
    # inner-tensor empties onto their CONSUMER ops. xDSL's printer drops attributes on
    # tensor.empty, so the binding key can't survive the text handoff on the empty itself;
    # a consuming linalg.generic (the dtype_cast / mul / dequant) does serialize its attrs.
    # Covers BOTH int8 (dequant) and fp8 (mul x scale) weight-only patterns.
    if quantization is not None and result.module is not None:
        try:
            from collections import deque

            # xDSL's printer drops attributes on tensor.empty AND on layout ops like
            # linalg.transpose / tensor.*_shape, so the binding key must land on the first
            # downstream op that DOES serialize its attrs (a linalg.generic / quant op).
            # BFS forward from each elided inner-tensor empty through the attr-dropping
            # pass-throughs and tag that carrier with prov.quant_inner_<operand-index>.
            _CARRIERS = ("linalg.generic", "builtin.unregistered")
            for _op in list(result.module.walk()):
                if _op.name != "tensor.empty" or "prov.quant_inner" not in _op.attributes:
                    continue
                _tag = _op.attributes["prov.quant_inner"]
                _q, _seen = deque([_op.results[0]]), set()
                while _q:
                    _val = _q.popleft()
                    for _use in list(_val.uses):
                        _c = _use.operation
                        if _c.name in _CARRIERS:
                            _c.attributes[f"prov.quant_inner_{_use.index}"] = _tag
                        elif id(_c) not in _seen:
                            _seen.add(id(_c))
                            for _r in _c.results:
                                _q.append(_r)
        except Exception:  # noqa: BLE001 - best-effort; runtime falls back to empty
            pass
    _qcount("after_bridge")
    if preserve_qdq and quantization is not None and result.module is not None:
        try:
            from m2m.transforms import fuse_qdq

            result.module = fuse_qdq(result.module)
        except Exception:  # noqa: BLE001
            pass
    _qcount("after_fuse_qdq")

    # Fully-standard mode: lower ALL extension ops (linalg_ext + quant_ext) to pure upstream
    # MLIR core dialects (linalg/scf/tensor/arith/math). The artifact then uses no custom
    # dialect at all -- a "purely MLIR supported" version.
    if fully_standard and result.module is not None:
        try:
            from m2m.transforms import to_standard

            result.module = to_standard(result.module)
        except Exception:  # noqa: BLE001
            pass

    if normalize is not None:
        if result.module is None:
            raise ValueError("normalize requires a parsed MLIR module")
        result.module = normalize(result.module, external_manifest)
        if not isinstance(result.module, ModuleOp):
            raise TypeError("normalize must return a ModuleOp")
        result.module.verify()

    mlir_text = (
        module_to_text(result.module, generic=capture_trace)
        if (normalize is not None or isinstance(quantization, ExternalQuantizationConfig)) and result.module is not None
        else result.mlir_text
        or (module_to_text(result.module, generic=capture_trace) if result.module is not None else "")
    )
    trace = None
    if capture_trace:
        from m2m.capture.trace import finalize_trace

        trace = finalize_trace(trace_graphs, mlir_text, path=result.path_taken, dispositions=result.trace_dispositions)
        if trace["precision"]["projections"]:
            result.diagnostics.append(
                "FP8 storage was projected to f32: diagnostic capture only, not native FP8 lowering"
            )
    return ConversionResult(
        mlir_text=mlir_text,
        module=result.module,
        path_taken=result.path_taken,
        output_type=output_type,
        diagnostics=list(result.diagnostics),
        capture_trace=trace,
        exported_program=exported_program,
        quantization_manifest=external_manifest,
    )


def coverage_report(
    model: Any,
    example_inputs: tuple[Any, ...],
    *,
    quantization: QuantizationConfig | None = None,
) -> dict[str, Any]:
    """Capture the model and report op-coverage: which ops are unsupported and
    what the self-updating loop resolved for each.

    Returns a dict with the decomposition targets applied and the list of
    unsupported-op resolutions (target + verification status).
    """
    from m2m.capture.torch_export import capture_frontend_artifact

    artifact = capture_frontend_artifact(model, example_inputs, quantization_config=quantization)
    return {
        "valid": artifact.validation.valid,
        "num_ops": getattr(artifact.validation, "num_ops", None),
        "decomposition_targets": list(artifact.decomposition_targets),
        "unsupported": [
            {
                "target": r.target,
                "strategy": getattr(r.classification, "strategy", None),
                "eager_reference_ok": getattr(r.verification, "eager_reference_ok", None),
            }
            for r in artifact.unsupported_resolutions
        ],
    }


__all__ = ["ConversionResult", "convert", "coverage_report"]
