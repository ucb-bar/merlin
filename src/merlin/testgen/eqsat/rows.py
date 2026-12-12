"""Generate and replay two equivalent programs over a design-provided pure tile."""
from __future__ import annotations

import hashlib
from pathlib import Path

from xdsl.dialects import builtin, equivalence, func, tensor
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, register_impls
from xdsl.interpreters.func import FuncFunctions
from xdsl.ir import Block, Region
from xdsl.parser import Parser

from merlin.compiler.global_opt.tile_rows import (
    _row_slice,
    add_row_packing,
    extract_row_packing,
)
from merlin.contracts.dialects.tile_runner import load_tile_dialect
from merlin.contracts.dialects.virtual import virtual_files


def row_pair_program(tile_op, template, shared_rhs=True):
    # Offset both slices to exercise index remapping on the packed LHS.
    lhs, rhs = [v.type for v in template.operands]
    out = template.results[0].type
    m, _ = out.get_shape()
    args = [lhs, lhs, rhs] if shared_rhs else [lhs, lhs, rhs, rhs]
    block = Block(arg_types=args)
    products = [tile_op.create(operands=[block.args[i], block.args[2 if shared_rhs else 2+i]],
                               result_types=[out]) for i in range(2)]
    split = m // 2
    slices = [_row_slice(products[0].results[0], m-split, split),
              _row_slice(products[1].results[0], 0, m-split)]
    concat = tensor.ConcatOp(slices, 0, out)
    block.add_ops([*products, *slices, concat, func.ReturnOp(concat)])
    return builtin.ModuleOp([func.FuncOp("forward", (args, [out]), Region(block))])


@register_impls
class _TileRowFunctions(InterpreterFunctions):
    @impl(tensor.ExtractSliceOp)
    def extract(self, interpreter, op, args):
        # The tested programs use dense contiguous rows in the generated tile byte ABI.
        (raw,) = args
        m, n = op.source.type.get_shape()
        row, col = op.static_offsets.get_values()
        count, width = op.static_sizes.get_values()
        if (col or width != n or tuple(op.static_strides.get_values()) != (1, 1)
                or not 0 <= row < row + count <= m or len(raw) % m):
            raise ValueError("expected an in-bounds contiguous full-row slice")
        pitch = len(raw) // m
        return (raw[row*pitch:(row+count)*pitch],)

    @impl(tensor.ConcatOp)
    def concat(self, interpreter, op, args):
        if op.dim.value.data != 0:
            raise ValueError("expected row concatenation")
        if isinstance(args[0], tuple):
            return (tuple(row for part in args for row in part),)
        return (b"".join(args),)


def evaluate_rows(program, args, tile_functions):
    """Execute the chosen tile implementation, with row slices and concatenation on the host."""
    intr = Interpreter(program)
    intr.register_implementations(FuncFunctions())
    intr.register_implementations(tile_functions)
    intr.register_implementations(_TileRowFunctions())
    function, = program.ops
    return intr.call_op(function.sym_name.data, args)[0]


def row_bindings(program, tile_op):
    """Track each output row's activation and ordered weight rows independently of its values."""
    @register_impls
    class Bindings(InterpreterFunctions):
        @impl(tile_op)
        def product(self, interpreter, op, args):
            activations, weights = args
            return (tuple((row, weights) for row in activations),)

    function, = program.ops
    tags = tuple(tuple((index, row) for row in range(arg.type.get_shape()[0]))
                 for index, arg in enumerate(function.args))
    return evaluate_rows(program, tags, Bindings())


def tile_row_experiment(design, mapping_name: str, directory: Path, source_path: Path | None = None, inputs=None):
    """Emit a real xDSL e-graph and execute its original and packed virtual-tile choices."""
    mapping = design.software["mappings"][mapping_name]
    m, n, k = mapping["tile"]
    reduction = design.numerics["reductions"][mapping["reduction"]]
    fmt = design.numerics["formats"]
    tile_name = f"tests/tile/{mapping_name}.mlir"
    files = virtual_files(design)
    if tile_name not in files or m < 2:
        raise ValueError("row packing needs a generated matrix tile with at least two rows")
    directory.mkdir(parents=True, exist_ok=True)
    # Use the class and interpreter produced by the real dialect generator.
    dialect_path = directory / "tile.py"
    dialect_path.write_text(files["dialect/tile/tile.py"])
    tile, ctx = load_tile_dialect(dialect_path, (tensor.Tensor, equivalence.Equivalence))
    template = Parser(ctx, files[tile_name]).parse_module()
    tile_op = getattr(tile, "Tile_" + mapping_name)
    op = next(item for item in template.walk() if isinstance(item, tile_op))
    source = (Parser(ctx, source_path.read_text()).parse_module() if source_path
              else row_pair_program(tile_op, op))
    source.verify()
    (directory / "source.mlir").write_text(str(source) + "\n")
    matches = add_row_packing(source, ctx, tile_op, (m,n,k))
    if not matches:
        return {"status": "no_matching_region", "mapping": mapping_name}
    (directory / "egraph.mlir").write_text(str(source) + "\n")
    alternatives = [extract_row_packing(source, ctx, i) for i in (0, 1)]
    for name, module in zip(("two-tiles", "row-packed"), alternatives, strict=True):
        (directory / (name + ".mlir")).write_text(str(module) + "\n")
    report = {"status": "matched", "mapping": mapping_name, "row_ranges": matches,
              "tile_mnk": [m,n,k], "operand_bits": fmt[reduction["operand"]]["bits"],
              "result_bits": fmt[reduction["result"]]["bits"], "weight_layout": "N,K" if mapping["transpose_weights"] else "K,N",
              "alternatives": [sum(isinstance(v, tile_op) for v in p.walk()) for p in alternatives]}
    negative = row_pair_program(tile_op, op, shared_rhs=False)
    if add_row_packing(negative, ctx, tile_op, (m, n, k)):
        raise ValueError("row packing combined distinct weight operands")
    report["distinct_weights_refused"] = True
    if inputs is None:
        return report

    result_bits = fmt[reduction["result"]]["bits"]
    function, = alternatives[0].ops
    if len(function.function_type.outputs) != 1 or function.function_type.outputs.data[0] != op.results[0].type:
        raise ValueError("numerical tile replay expects one full output tile")
    names = ([f"arg{i}.bin" for i in range(len(function.args))] if source_path else
             ["a0.bin", "a1.bin", "weight.bin"])
    args = tuple((Path(inputs) / name).read_bytes() for name in names)
    outputs = [evaluate_rows(module, args, tile.TileFunctions()) for module in alternatives]
    if outputs[0] != outputs[1] or len(outputs[0]) * 8 != m * n * result_bits:
        raise ValueError("row packing changed the output tile")
    (directory / "output.bin").write_bytes(outputs[0])
    return {**report, "exact_output_elements": m*n, "execution": "generated xDSL tile interpreter",
            "input_sha256": [hashlib.sha256(arg).hexdigest() for arg in args],
            "output_sha256": hashlib.sha256(outputs[0]).hexdigest()}
