"""Shared capture source identity and preapplied selection helpers."""

import hashlib
import json


def unavailable_original_snapshot(reason="selected model2MLIR does not expose frontend capture tracing"):
    """Keep unavailable source identity explicit through capture failure paths."""
    return {"status": "unavailable", "stage": "original", "reason": reason}


def external_original_snapshot(
    exported, selection, config, original_snapshot, *, trace_supported, preapplied_identity=None, provenance=None
):
    """Attest only the explicitly selected external export as the numeric source."""
    if preapplied_identity is not None and (not trace_supported or exported is None):
        raise ValueError("preapplied source identity requires an exact ExportedProgram and frontend tracing")
    if not trace_supported or exported is None:
        return original_snapshot
    from m2m.capture.trace import snapshot_exported_program

    if preapplied_identity is not None:
        if all(selection):
            raise ValueError("preapplied export identity cannot replace an external adapter selection")
        if not isinstance(provenance, dict) or provenance.get("loader_provenance_status") != "declared":
            raise ValueError("preapplied export requires declared loader provenance")
        declared = provenance["loader_provenance"]
        for key in ("quantization_id", "quantization_plan_sha256"):
            if declared.get(key) != preapplied_identity[key]:
                raise ValueError(f"preapplied export {key} differs from selected source identity")
        snapshot = snapshot_exported_program(exported, stage="original")
        if snapshot["sha256"] != preapplied_identity["source_export_sha256"]:
            raise ValueError("preapplied export graph differs from selected source SHA-256")
        return snapshot
    if not all(selection):
        return original_snapshot
    from m2m.capture.external_quantization import validate_manifest

    # The selected external export is the numeric source, not an earlier
    # floating-point model. Authenticate it before stamping this exact graph;
    # conversion must consume the same export without recapture or casts.
    validate_manifest(getattr(exported, "_m2m_external_quantization_manifest", None), config)
    return snapshot_exported_program(exported, stage="original")


def bundle_metadata(conversion_result):
    """Derive buffer roles from the same prepared export used by conversion."""
    if __package__:
        from ._pt2_capture_worker import _read_only_buffer_arguments
    else:
        from _pt2_capture_worker import _read_only_buffer_arguments

    exported = conversion_result.exported_program
    return {"read_only_buffer_arguments": _read_only_buffer_arguments(exported) if exported is not None else []}


def add_arguments(parser):
    parser.add_argument(
        "--already-quantized",
        action="store_true",
        help="capture the loader's own materialized numeric graph without applying a TorchAO recipe or scheme",
    )
    parser.add_argument("--quant-adapter", default="", help="installed external quantization adapter")
    parser.add_argument("--contract", default="", help="selected external contract JSON")
    parser.add_argument("--policy", default="", help="selected external policy JSON")
    parser.add_argument(
        "--expected-contract-sha256", default="", help="expected contract SHA-256 from the source receipt"
    )
    parser.add_argument("--expected-policy-sha256", default="", help="expected policy SHA-256 from the source receipt")
    parser.add_argument(
        "--source-export-sha256",
        default="",
        help="independently selected SHA-256 of the exact preapplied ExportedProgram snapshot",
    )
    parser.add_argument(
        "--quantization-id", default="", help="selected quantization plan identity for a preapplied export"
    )
    parser.add_argument(
        "--quantization-plan-sha256", default="", help="independently selected quantization plan byte SHA-256"
    )
    parser.add_argument(
        "--normalization-manifest-sha256",
        default="",
        help="selected source-bound manifest SHA-256 for an opt-in preapplied native normalization",
    )


def select_external(args, parser):
    selection = tuple(getattr(args, name, "") for name in ("quant_adapter", "contract", "policy"))
    digests = tuple(getattr(args, name, "") for name in ("expected_contract_sha256", "expected_policy_sha256"))
    if any(selection) and (not all(selection) or not args.already_quantized):
        parser.error("--quant-adapter, --contract, and --policy require each other and --already-quantized")
    if any(digests) and not all(selection):
        parser.error("expected source digests require an external quantization selection")
    for digest in digests:
        if digest and (len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)):
            parser.error("expected source digests must be lowercase SHA-256 values")
    preapplied = preapplied_export_identity(args, parser)
    if preapplied is not None and all(selection):
        parser.error("preapplied export identity and external adapter selection are mutually exclusive")
    normalizer_digest = getattr(args, "normalization_manifest_sha256", "")
    if normalizer_digest and (preapplied is None or not _sha256(normalizer_digest)):
        parser.error("preapplied normalization needs selected export identity and a lowercase manifest SHA-256")
    return selection


def preapplied_export_identity(args, parser):
    keys = ("source_export_sha256", "quantization_id", "quantization_plan_sha256")
    values = {key: getattr(args, key, "") for key in keys}
    if not any(values.values()):
        return None
    if not args.already_quantized or not all(values.values()):
        parser.error("preapplied export identity needs all three digests and --already-quantized")
    if any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in values.values()):
        parser.error("preapplied export identity must contain lowercase SHA-256 values")
    return values


def prepared_module(model, *, already_quantized):
    # External adapters return an ExportedProgram with node-bound receipts. Calling
    # eval() on its unlifted module is unsupported, and re-export would stale those
    # bindings. The PT2 file worker does not accept loader-owned adapter selection.
    exported = model if hasattr(model, "graph_signature") and hasattr(model, "graph_module") else None
    if exported is not None:
        if not already_quantized:
            raise ValueError("an exported loader requires --already-quantized to preserve capture semantics")
        return exported, exported.module()
    model.eval()
    return None, model


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def normalization_options(loader, selection, *, preapplied_identity=None, manifest_sha256=""):
    if not all(selection) and not manifest_sha256:
        return {}
    normalize = getattr(loader, "normalize_capture", None)
    if not callable(normalize):
        raise ValueError("selected loader must expose normalize_capture(module, manifest)")
    if all(selection):
        return {"normalize": normalize}
    manifest_fn = getattr(loader, "get_normalization_manifest", None)
    if preapplied_identity is None or not callable(manifest_fn):
        raise ValueError("preapplied normalization requires selected identity and loader manifest")
    manifest = manifest_fn()
    if not isinstance(manifest, dict):
        raise ValueError("preapplied normalization manifest is missing")
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("preapplied normalization manifest differs from selected SHA-256")
    for key in ("source_export_sha256", "quantization_id", "quantization_plan_sha256"):
        if manifest.get(key) != preapplied_identity[key]:
            raise ValueError(f"preapplied normalization manifest {key} differs from selected identity")
    return {"normalize": normalize, "normalization_manifest": manifest}


def quantization(args, selection, *, recipe, quant_for):
    """Select a capture configuration without reapplying a loader's numerical transforms."""
    q = None if (recipe is not None or args.already_quantized) else quant_for(args.dtype, args.scheme or None)
    if all(selection):
        from m2m.capture.external_quantization import ExternalQuantizationConfig

        q = ExternalQuantizationConfig(
            *selection,
            getattr(args, "expected_contract_sha256", "") or None,
            getattr(args, "expected_policy_sha256", "") or None,
        )
    quant_stats = (
        {"applied": False, "why": "the loader declares its numeric graph already materialized"}
        if args.already_quantized
        else None
    )
    return q, quant_stats
