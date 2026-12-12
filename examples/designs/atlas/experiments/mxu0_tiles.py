"""Lower a captured finite product or row plan to the generated atlas_tile dialect."""

from xdsl.dialects.builtin import ModuleOp

PASS = "convert-input-to-atlas-tile"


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
            if (
                col == 0
                and width == pitch
                and 0 <= start < start + rows <= height
                and tuple(op.static_strides.get_values()) == (1, 1)
                and op.result.type.get_shape() == (rows, width)
            ):
                continue
        if isinstance(op, tensor.ConcatOp) and op.dim.value.data == 0:
            continue
        if isinstance(op, func.ReturnOp) and len(op.operands) == 1:
            continue
        raise ValueError(f"unsupported row graph operation: {op.name}")
    if policy == "pack" and add_row_packing(module, ctx, product, (32, 32, 32)):
        return extract_row_packing(module, ctx, 1)
    return module


def tile_kernel(source, witness):
    """Outline the typed product whose operands are supplied by the compiled host prefix."""
    from atlas_mlir.dialect.tile.tile import Tile_mxu0_matmul
    from xdsl.dialects import func
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir

    ops = list(ir.entry_function(source).body.block.ops)
    types = [ops[i].results[0].type for i in witness["operand_ops"]]
    root = witness["source_root"] if "source_root" in witness else witness["root"]
    output = ops[root].results[0].type
    block = Block(arg_types=types)
    tile = Tile_mxu0_matmul.create(operands=block.args, result_types=[output])
    block.add_ops([tile, func.ReturnOp(tile)])
    kernel = ModuleOp([func.FuncOp("forward", (types, [output]), Region(block))])
    kernel.verify()
    return kernel


def matrix_kernel(plan, block):
    """Lower logical matrix tiles in checked K-major order within each resident output block."""
    from atlas_mlir.dialect.tile import tile
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from merlin.compiler.schedule.blocks import (
        Compute,
        Contraction,
        Geometry,
        Preload,
        schedule_contraction,
    )

    m, n, k = plan["tile_mnk"]
    mt, nt, kt = plan["grid_mnk"]
    lhs = builtin.TensorType(builtin.f8E4M3FN, [m, k])
    weights = builtin.TensorType(builtin.f8E4M3FN, [n, k])
    output = builtin.TensorType(builtin.bf16, [m, n])
    inputs = [lhs] * (mt * kt) + [weights] * (nt * kt)
    body = Block(arg_types=inputs)
    sums = {}
    for row in range(0, mt, block["m"]):
        for col in range(0, nt, block["n"]):
            rows, cols = min(mt - row, block["m"]), min(nt - col, block["n"])
            # The scheduling core addresses whole SSA tiles here. Physical placement
            # happens during instruction selection, with one live panel per role.
            geometry = Geometry(1, (rows + cols) * kt, None, rows * cols, True)
            schedule = schedule_contraction(Contraction(rows, kt, cols), geometry)
            for op in schedule.ops:
                if isinstance(op, Preload) and op.weight_block is not None:
                    _, j = op.weight_block
                if isinstance(op, Compute):
                    i, t = op.input_block
                    key = (row + i, col + j)
                    args = [body.args[key[0] * kt + t], body.args[(mt + key[1]) * kt + t]]
                    product = tile.Tile_mxu0_matmul
                    if t:
                        product = tile.Tile_mxu0_matmul_acc
                        args.append(sums[key])
                    dot = product.create(operands=args, result_types=[output])
                    body.add_op(dot)
                    sums[key] = dot.results[0]
    body.add_op(func.ReturnOp(*(sums[key] for key in sorted(sums))))
    kernel = ModuleOp([func.FuncOp("forward", (inputs, [output] * (mt * nt)), Region(body))])
    kernel.verify()
    return kernel
