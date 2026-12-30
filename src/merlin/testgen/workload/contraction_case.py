"""Capture a shared-weight hardware tile from a verified application matmul."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import is_anchored, virtual_tile_signatures
from merlin.testgen.quantization.floating import capture
from merlin.testgen.workload.contraction_tiles import (
    capture_contraction_case,
    captured_contraction,
)
from merlin.testgen.workload.tile_references import (
    reference_module,
    reference_source,
    register_tile,
)


def _transposed_fp8_quantize(design, mapping, directory, left, right):
    import torch

    capture(design, mapping, directory, logical_inputs=(left, right))
    with np.load(directory / "tensors.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["lhs"], left, strict=True)
        np.testing.assert_array_equal(arrays["rhs"], right.T, strict=True)
        return tuple(torch.from_numpy(arrays[name]).view(torch.float8_e4m3fn) for name in ("lhs_fp8", "rhs_fp8"))


def build(design, section_bundle, out, *, program, mapping, rows=None, column=0, reduction=0,
          fqn=None, region=None, operation=None, mxq=None, batch_index=None, full_reduction=False):
    """Publish one verified shared-weight tile program using live source tensor panels."""
    import torch

    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    signature = virtual_tile_signatures(design).get(mapping)
    if full_reduction:
        from merlin.testgen.workload.reduction_case import build_reduction

        if signature is None or not is_anchored(design, mapping) or not signature.seeded:
            raise ValueError("complete K capture requires an admitted anchored tile with seed input")
        if reduction:
            raise ValueError("a complete reduction starts at K=0")
        source = captured_contraction(section_bundle, program, fqn=fqn, region=region, operation=operation,
                                      batch_index=batch_index)
        return build_reduction(design, mapping, signature, source, out, rows=rows, column=column)
    if signature is None or is_anchored(design, mapping) or signature.packed_format:
        raise ValueError(f"{design.name}.{mapping} does not expose an unanchored matrix tile")
    formats = signature.element, signature.result, signature.transposed
    integer = formats == ("i8", "i32", False) and not signature.lane_precision
    transposed_fp8 = formats == ("f8E4M3FN", "bf16", True) and not signature.lane_precision
    mx = formats == ("i8", "bf16", False) and bool(signature.lane_precision)
    if not (integer or transposed_fp8 or mx):
        raise ValueError(f"{design.name}.{mapping} has no CPU reference for application panels")
    if integer and batch_index is not None:
        raise ValueError("this batched witness requires an FP32 source")
    reference_kind = "signed_i8_i32" if integer else "ordered_fp8_bf16" if transposed_fp8 else "mxq_mxfp8"
    m, n, k = signature.mnk
    contraction = captured_contraction(
        section_bundle, program, fqn=fqn, region=region, operation=operation, integer=integer, batch_index=batch_index
    )
    rows = (0, m) if rows is None else tuple(rows)
    if len(rows) < 2 or len(set(rows)) != len(rows):
        raise ValueError("select at least two distinct activation row offsets")
    tiles = contraction.panels(signature, rows=rows, column=column, reduction=reduction)
    chosen_weight = tiles[0].rhs
    floating = out / ("pytorch-i8" if integer else "pytorch-fp8")
    bound = out / "bound"
    cpu_reference = {"kind": reference_kind, "unit": design.name, "output_shape": [m, n]}
    runtime = nullcontext()
    if mx:
        from merlin.testgen.quantization import mxquant as upstream_source

        if mxq is None:
            raise ValueError("MXFP8 requires a pinned MXQuant archive or checkout")
        runtime = upstream_source.MXQuantSource.read(mxq).activate(bound / "upstream")
    with runtime as upstream:
        if mx:
            cpu_reference.update(lanes=signature.lane_precision,
                                 upstream={"revision": upstream_source.REVISION, "mxq_tree_sha256": upstream_source.package_digest(upstream)})
        recipe = reference_recipe(design, mapping)
        identity = register_tile(recipe, cpu_reference)
        folders = {tile.rows: floating / f"row-tile-{index}" for index, tile in enumerate(tiles)}
        reference = reference_module(reference_kind)
        if integer:
            evaluate = reference.signed_i8_i32_tile
        elif transposed_fp8:
            evaluate = reference.ordered_fp8_tile
        else:
            from merlin.testgen.quantization.block_reference import encode_fp8

            evaluate = reference.mx_fp8_tile(signature.lane_precision)
            scale = design.numerics["policy"]["operand_scale"]

        def encode(tile):
            if transposed_fp8:
                return _transposed_fp8_quantize(design, mapping, folders[tile.rows], tile.lhs, tile.rhs)
            operands = torch.from_numpy(tile.lhs), torch.from_numpy(tile.rhs)
            return operands if integer else encode_fp8(signature, scale, *operands)

        def golden(lhs, rhs):
            result = evaluate(lhs, rhs)
            return (result if integer else result.view(torch.uint16)).numpy()

        record, encoded, expected = capture_contraction_case(
            design, bound, "shared_rhs", bound / "pytorch", identity, tiles,
            encode=encode, golden=golden, recipe=recipe, reference=cpu_reference,
            reference_source=reference_source(reference_kind),
        )

    panels = []
    for tile, (lhs, rhs), words in zip(tiles, encoded, expected, strict=True):
        folder = folders[tile.rows]
        tensors = folder / "tensors.npz"
        if transposed_fp8:
            with np.load(tensors, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["result_bf16"], words, strict=True)
        else:
            folder.mkdir(parents=True)
            if integer:
                np.savez(tensors, lhs=tile.lhs, rhs=tile.rhs, result=words)
            else:
                np.savez(tensors, lhs=tile.lhs, rhs=tile.rhs,
                         lhs_packed=lhs.numpy(), rhs_packed=rhs.numpy(), result_bf16=words)
        panel = dict(zip(("m", "n", "k"), tile.intervals, strict=True))
        panel.update(activation_source_sha256=sha256_bytes(tile.lhs.tobytes()),
                     tensors_sha256=sha256_file(tensors))
        if not integer:
            restored = torch.from_numpy(words).view(torch.bfloat16).float().numpy()
            precision = tile.compare_float(restored)
            panel["fp32_panel_comparison"] = {key: precision[key] for key in ("exact", "max_abs", "rel_l2", "cosine")}
        if transposed_fp8:
            panel.update(pytorch_export_sha256=sha256_file(folder / "program.pt2"),
                         model2mlir_sha256=sha256_file(folder / "program.mlir"))
        panels.append(panel)

    labels = _panel_labels(len(tiles))
    weight_source = np.ascontiguousarray(chosen_weight.T if transposed_fp8 else chosen_weight)
    lhs_depth = "K+1" if mx else "K"
    weight_order = "N,K" if transposed_fp8 else f"{lhs_depth},N"
    scope = (f"One exact K{k} contribution per output panel from the deployed i8 activation and weight."
             if integer else f"One explicitly quantized K{k} contribution per output panel. "
             "The FP32 source matmul, remaining K panels and whole-model quality require separate checks.")
    receipt = {
        "schema": f"merlin.tutorial.{design.name}_application_tile.v1",
        "source": contraction.source, "panels": panels, "tile_mkn": [m, k, n],
        "weight_source_sha256": sha256_bytes(weight_source.tobytes()),
        "weight_operand_sha256": sha256_bytes(encoded[0][1].view(torch.int8).numpy().tobytes()),
        "tile_argument_order": [*(f"{label}_activation[M,{lhs_depth}]" for label in labels),
                                f"shared_weight[{weight_order}]"],
        "tile_tensor_shapes": signature.shapes,
        "tile_result_order": [f"{label}_result[M,N]" for label in labels],
        "design_sha256": design.sha256, "recipe": recipe, "bound_bundle": "bound/bundle",
        "verification": record, "scope": scope,
    }
    if mx:
        receipt["scale_payload"] = {"format": "E8M0", "activation": "last column", "weight": "last row"}
        receipt["upstream"] = cpu_reference["upstream"]
    write_pretty_json(out / "application-witness.json", receipt)
    return receipt


def _panel_labels(count):
    return ("first", "second") if count == 2 else tuple(f"panel{index}" for index in range(count))


def configure(parser):
    parser.add_argument("section_bundle", type=Path)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--program", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--row", type=int, action="append", help="activation row offset (repeat for each panel)")
    parser.add_argument("--column", type=int, default=0, help="shared weight column offset")
    parser.add_argument("--reduction", type=int, default=0, help="first reduction lane")
    parser.add_argument("--full-reduction", action="store_true", help="retain every seeded K update per output tile")
    parser.add_argument("--fqn")
    parser.add_argument("--region")
    parser.add_argument("--op-index", type=int)
    parser.add_argument("--batch-index", type=int, help="batch lane of an ordered FP32 batched matmul")
    parser.add_argument("--mxq", type=Path, help="pinned MXQuant archive or checkout for block-scaled operands")
    parser.set_defaults(func=_run)


def _run(args):
    import torch

    if torch.backends.cpu.get_cpu_capability().lower() != "default":
        raise SystemExit("set ATEN_CPU_CAPABILITY=default before starting the CPU frontend")
    torch.set_num_threads(1)
    report = build(
        load_design(args.design), args.section_bundle, args.out, program=args.program, mapping=args.mapping,
        rows=args.row, column=args.column, reduction=args.reduction, fqn=args.fqn, region=args.region,
        operation=args.op_index, mxq=args.mxq, batch_index=args.batch_index, full_reduction=args.full_reduction,
    )
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
