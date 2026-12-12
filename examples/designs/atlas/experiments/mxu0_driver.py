"""Encode the physical instruction stream emitted by the candidate's MXU0 lowering."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from xdsl.dialects.builtin import IntegerAttr, ModuleOp


def row_plan(source, policy):
    """Compile an already-tiled row graph; each typed MXU0 op calls the same device kernel."""
    from atlas_mlir.dialect.tile import tile
    from xdsl.dialects import equivalence, func, tensor
    from xdsl.parser import Parser

    from merlin.compiler.discovery.tile_rows import product_metadata_supported
    from merlin.compiler.frontend import ir
    from merlin.compiler.global_opt.tile_rows import (
        add_row_packing,
        extract_row_packing,
    )

    ctx = ir.context(dialects=(tile.Tile, equivalence.Equivalence))
    module = Parser(ctx, source).parse_module()
    module.verify()
    function = ir.entry_function(module)
    product = tile.Tile_mxu0_matmul
    if len(list(module.ops)) != 1 or len(function.body.blocks) != 1:
        raise ValueError("expected one straight-line row graph")
    ops = list(function.body.block.ops)
    if not any(isinstance(op, product) for op in ops):
        raise ValueError("expected a typed MXU0 product")
    for op in ops:
        if isinstance(op, product) and product_metadata_supported(op):
            continue
        if isinstance(op, tensor.ExtractSliceOp) and len(op.operands) == 1:
            start, col = op.static_offsets.get_values()
            rows, width = op.static_sizes.get_values()
            height, pitch = op.source.type.get_shape()
            if (col == 0 and width == pitch and 0 <= start < start + rows <= height
                    and tuple(op.static_strides.get_values()) == (1, 1)
                    and op.result.type.get_shape() == (rows, width)):
                continue
        if isinstance(op, tensor.ConcatOp) and op.dim.value.data == 0:
            continue
        if isinstance(op, func.ReturnOp) and len(op.operands) == 1:
            continue
        raise ValueError(f"unsupported row graph operation: {op.name}")
    if policy == "pack" and add_row_packing(module, ctx, product, (32, 32, 32)):
        return extract_row_packing(module, ctx, 1)
    return module


def main():
    from _repo import install
    from mapping import lower

    install()
    from atlas_mlir.dialect.isa import machine  # Generated locally from the Atlas spec.

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context")
    parser.add_argument("--row-policy", choices=("source", "pack"))
    args = parser.parse_args()
    context = json.loads(Path(os.environ["MERLIN_DISPATCH_CANDIDATES"]).read_text())
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != context["input_sha256"]:
        raise ValueError("stale discovery context")
    ops = [machine.Start.create(result_types=[machine.State()])]

    def emit(name, **fields):
        op = getattr(machine, "Inst_" + name.lower())
        attrs = {"word_" + k: IntegerAttr(v, machine.U64) for k, v in fields.items()}
        ops.append(op.create(operands=[ops[-1].results[0]], result_types=[machine.State()], attributes=attrs))

    record = {"schema": "merlin.oot.compile", "abi": "atlas.mxu0.dram", "artifact": "program.bin"}
    projections = [p for section in ("conditional_row_plans", "conditional_tile_slices")
                   for p in context.get(section, ()) if p["mapping"] == "mxu0_matmul"]
    if len(projections) > 1:
        raise ValueError("ambiguous captured MXU0 plan")
    selected = next(iter(projections), None)
    if selected:
        from merlin.compiler.discovery.finite_projection import operand_program
        from merlin.compiler.frontend import ir

        operands = operand_program(ir.parse(args.input.read_text()), selected["operand_ops"])
        (args.out / "operands.mlir").write_text(ir.print_generic(operands))
        record.update(host_operands="operands.mlir", requirements=selected["requirements"])
    if selected and "result_program" in selected:
        from mapping import emit_tile

        if args.row_policy:
            raise ValueError("a sliced single tile has no row-packing choice")
        (args.out / "result.mlir").write_text(selected["result_program"])
        record.update(abi="atlas.mxu0.slice", host_result="result.mlir")
        emit_tile(emit)
    elif args.row_policy or selected:
        from mapping import emit_tile

        source = selected["tile_program"] if selected else args.input.read_text()
        if selected:
            record["source_arguments"] = selected["source_arguments"]
        rows = row_plan(source, args.row_policy or "pack")
        (args.out / "rows.mlir").write_text(str(rows) + "\n")
        record.update(abi="atlas.mxu0.rows", host_plan="rows.mlir")
        emit_tile(emit)
    else:
        lower(context, emit)
    module = ModuleOp(ops)
    machine.verify_stream(module, machine.catalog)
    (args.out / "machine.mlir").write_text(str(module) + "\n")
    (args.out / "program.bin").write_bytes(b"".join(op.encoded()["word"].to_bytes(4, "little") for op in ops[1:]))
    (args.out / "compile.json").write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
