"""Encode the physical instruction stream emitted by the candidate's MXU0 lowering."""
import argparse
import hashlib
import json
import os
from functools import partial
from pathlib import Path


def main():
    from _repo import install

    install()
    from atlas_mlir.conversion import input_to_tile, tile_to_isa
    from mapping import lower

    from merlin.compiler.discovery.finite_projection import (
        operand_program,
        result_bindings,
    )
    from merlin.compiler.frontend import ir

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context")
    parser.add_argument("--row-policy", choices=("source", "pack"))
    args = parser.parse_args()
    candidates = os.environ.get("MERLIN_DISPATCH_CANDIDATES")
    if not candidates:
        parser.error("compile with MERLIN_OOT_DESIGN pointing to the Atlas spec to derive dispatch candidates")
    source_bytes = args.input.read_bytes()
    context = json.loads(Path(candidates).read_text())
    if hashlib.sha256(source_bytes).hexdigest() != context["input_sha256"]:
        raise ValueError("stale discovery context")
    record = {"schema": "merlin.oot.compile", "abi": "atlas.mxu0.dram", "artifact": "program.bin"}
    projections = [p for section in ("conditional_row_plans", "conditional_tile_slices", "conditional_row_tiles")
                   for p in context.get(section, ()) if p["mapping"] == "mxu0_matmul"]
    if len(projections) > 1:
        raise ValueError("ambiguous captured MXU0 plan")
    selected = next(iter(projections), None)
    if selected and "result_program" in selected:
        from mapping import emit_tile

        if args.row_policy:
            raise ValueError("a sliced single tile has no row-packing choice")
        (args.out / "result.mlir").write_text(selected["result_program"])
        record.update(abi="atlas.mxu0.slice", host_result="result.mlir")
        lowering = emit_tile
    elif args.row_policy or selected:
        from mapping import emit_tile

        source = selected["tile_program"] if selected else source_bytes.decode()
        if selected:
            record["source_arguments"] = selected["source_arguments"]
        rows = input_to_tile.row_plan(source, args.row_policy or "pack")
        (args.out / "rows.mlir").write_text(str(rows) + "\n")
        record.update(abi="atlas.mxu0.rows", host_plan="rows.mlir")
        lowering = emit_tile
    else:
        lowering = partial(lower, context)
        witnesses = [w for w in context.get("conditional_candidates", ()) if w["mapping"] == "mxu0_matmul"]
        if len(witnesses) != 1:
            raise ValueError("expected one conditional MXU0 product")
        selected, = witnesses
    if selected:
        source_module = ir.parse(source_bytes.decode())
        operands = operand_program(source_module, selected["operand_ops"])
        (args.out / "operands.mlir").write_text(ir.print_generic(operands))
        record.update(host_operands="operands.mlir", requirements=selected["requirements"])
        if record["abi"] == "atlas.mxu0.dram":
            record["result_bindings"] = result_bindings(source_module, selected)
        if record["abi"] != "atlas.mxu0.rows":
            (args.out / "tile.mlir").write_text(str(input_to_tile.tile_kernel(source_module, selected)) + "\n")
    machine_ir, image = tile_to_isa.encode_kernel(lowering)
    (args.out / "machine.mlir").write_text(machine_ir)
    (args.out / "program.bin").write_bytes(image)
    record.update(
        stages=[{"level": "tile", "ir": record.get("host_plan", "tile.mlir")}, {"level": "isa", "ir": "machine.mlir"}],
        passes=[input_to_tile.PASS, tile_to_isa.PASS],
        image_sha256=hashlib.sha256(image).hexdigest(),
    )
    (args.out / "compile.json").write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
