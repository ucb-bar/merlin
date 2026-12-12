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
    if args.row_policy or context.get("conditional_row_plans"):
        from mapping import emit_tile

        row_source = args.input.read_text()
        if "conditional_row_plans" in context:
            from merlin.compiler.discovery.finite_rows import operand_program
            from merlin.compiler.frontend import ir

            plans = [p for p in context["conditional_row_plans"] if p["mapping"] == "mxu0_matmul"]
            if len(plans) != 1:
                raise ValueError("expected one captured MXU0 row plan")
            plan, = plans
            operands = operand_program(ir.parse(row_source), plan)
            (args.out / "operands.mlir").write_text(ir.print_generic(operands))
            record["host_operands"] = "operands.mlir"
            row_source = plan["tile_program"]
            # Host quantization binds these source arguments to the virtual function's FP8 inputs.
            record["source_arguments"] = plan["source_arguments"]
            record["requirements"] = plan["requirements"]
        plan = row_plan(row_source, args.row_policy or "pack")
        (args.out / "rows.mlir").write_text(str(plan) + "\n")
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
