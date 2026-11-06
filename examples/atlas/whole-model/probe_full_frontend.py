#!/usr/bin/env python3
"""Try lowering a pinned full Meta export to Linalg without executing the model.

This is a compiler readiness probe. Meta parameters have no bytes, so an emitted
module is never a staged capture or a numerical qualification artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import export_gemma_shapes
import export_pi05_shapes


def probe(exported, *, mlir: Path) -> dict:
    from m2m.capture.torch_export import _prepare_exported_program
    from m2m.capture.torch_mlir_bridge import bridge_fx_graph, module_to_text
    from m2m.ir.torchmlir_decomps import inline_set_grad_hops, torch_mlir_gap_decompositions

    for _ in range(8):
        if not inline_set_grad_hops(exported.graph_module):
            break
    prepared, _ = _prepare_exported_program(
        exported,
        run_default_decompositions=True,
        export_decomposition_table=torch_mlir_gap_decompositions(),
    )
    for _ in range(8):
        if not inline_set_grad_hops(prepared.graph_module):
            break

    result = bridge_fx_graph(
        prepared,
        (),
        exported_program=prepared,
        use_torch_mlir=False,
        emit_named_ops=False,
    )
    record = {
        "status": "frontend_refused",
        "path_taken": result.path_taken,
        "diagnostics": result.diagnostics,
        "linalg_sha256": None,
        "linalg_bytes": None,
        "prepared_call_count": sum(node.op == "call_function" for node in prepared.graph.nodes),
        "import_diagnostic_counts": [
            {"level": level, "message": message, "count": count}
            for (level, message), count in sorted(
                Counter((row["level"], row["message"]) for row in result.import_diagnostics).items(),
                key=lambda item: (-item[1], item[0]),
            )
        ],
    }
    if result.module is not None:
        text = module_to_text(result.module)
        data = text.encode()
        mlir.write_bytes(data)
        record.update(
            status="linalg_emitted_diagnostic",
            linalg_sha256=hashlib.sha256(data).hexdigest(),
            linalg_bytes=len(data),
        )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("gemma-prefill", "gemma-decode", "pi05"))
    parser.add_argument(
        "--gemma-layers",
        type=int,
        default=26,
        help="Number of decoder layers in the diagnostic Gemma export (default: all 26)",
    )
    parser.add_argument("--model2mlir", required=True, type=Path)
    parser.add_argument("--openpi-source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    mlir = args.out.with_suffix(".mlir")
    if args.out.exists() or mlir.exists():
        parser.error("fresh output paths required")
    spec = json.loads(export_gemma_shapes.SPEC.read_text())
    if not 1 <= args.gemma_layers <= spec["gemma2_2b"]["layers"]:
        parser.error("--gemma-layers must be between 1 and the pinned full-model layer count")
    if args.model == "pi05" and args.gemma_layers != spec["gemma2_2b"]["layers"]:
        parser.error("--gemma-layers applies only to Gemma")
    if args.model == "pi05":
        if args.openpi_source is None:
            parser.error("pi05 requires --openpi-source")
        observed, exported = export_pi05_shapes.export(
            args.model2mlir.resolve(), args.openpi_source.resolve(), spec, return_program=True
        )
    else:
        phase = args.model.removeprefix("gemma-")
        observed, exported = export_gemma_shapes.export(
            args.model2mlir.resolve(),
            spec,
            layers=args.gemma_layers,
            sequence=128 if phase == "prefill" else 1,
            phase=phase,
            capacity=160,
            return_program=True,
        )
    result = probe(exported, mlir=mlir)
    report = {
        "schema": "merlin.atlas_full_frontend_probe.v1",
        "model": args.model,
        "gemma_layers": args.gemma_layers if args.model != "pi05" else None,
        "source_contract_sha256": observed["source_contract_sha256"],
        "observed_call_count": len(observed["nodes"]),
        "observed_group_count": len(observed["groups"]),
        "evidence": "random_init_meta_no_checkpoint_no_numerical_values",
        "application_status": "not_compiled",
        "application_blockers": [
            "No value-bearing staged capture, weight archive, or Atlas precision policy exists for this model",
            "The emitted Linalg, if any, has source float semantics and is diagnostic only",
        ],
        **result,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"model": args.model, "status": report["status"], "diagnostics": result["diagnostics"]}))


if __name__ == "__main__":
    main()
