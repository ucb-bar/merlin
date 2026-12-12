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
        returned_projection,
        select_plan,
    )
    from merlin.compiler.frontend import ir

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context")
    parser.add_argument("--row-policy", choices=("source", "pack"))
    parser.add_argument("--matrix-block", nargs=2, type=int, metavar=("M", "N"))
    args = parser.parse_args()
    candidates = os.environ.get("MERLIN_DISPATCH_CANDIDATES")
    if not candidates:
        parser.error("compile with MERLIN_OOT_DESIGN pointing to the Atlas spec to derive dispatch candidates")
    source_bytes = args.input.read_bytes()
    context = json.loads(Path(candidates).read_text())
    if hashlib.sha256(source_bytes).hexdigest() != context["input_sha256"]:
        raise ValueError("stale discovery context")
    record = {"schema": "merlin.oot.compile", "abi": "atlas.mxu0.dram", "artifact": "program.bin"}
    projection = returned_projection(context, "mxu0_matmul")
    selected = projection[1] if projection else None
    if projection and projection[0] == "conditional_matrices":
        blocks = selected["blocks"]
        if args.matrix_block:
            blocks = [b for b in blocks if [b["m"], b["n"]] == args.matrix_block]
        if not blocks or args.row_policy:
            raise ValueError("requested schedule is not a legal matrix block")
        block = min(blocks, key=lambda b: (b["requested_operand_bytes"], b["rhs_loads"]))
        kernel = input_to_tile.matrix_kernel(selected, block)
        (args.out / "tile.mlir").write_text(str(kernel) + "\n")
        record.update(abi="atlas.mxu0.matrix", requirements=selected["requirements"], block=block)
        lowering = partial(tile_to_isa.emit_matrix, kernel, selected)
    elif selected and "result_program" in selected:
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
        selected = select_plan(context, "conditional_candidates", "mxu0_matmul")
    if selected and record["abi"] != "atlas.mxu0.matrix":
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
