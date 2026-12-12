"""Freeze and replay a source-derived row tiling against an unblocked ordered product."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from xdsl.dialects import builtin, tensor
from xdsl.parser import Parser

from merlin.common.digest import write_pretty_json
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts.dialects.tile_runner import load_tile_dialect
from merlin.contracts.dialects.virtual import virtual_files
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.testgen.eqsat.rows import evaluate_rows
from merlin.verification.ordered_fp8 import ordered_bf16_words
from merlin.verification.reference import evaluate

from .floating import _inputs, _model, _quantized_bytes


def read_row_tiles(directory: Path, recipe: dict):
    """Recompute the full output using the original argument bindings and independent quantizer."""
    case = json.loads((directory / "row-tiles.json").read_text())
    m, n, k = recipe["tile_mnk"]
    shape = case.get("logical_mnk")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or type(shape[0]) is not int
        or shape[0] <= m
        or shape[1:] != [n, k]
    ):
        raise ValueError(
            "row-tile output width and reduction length must match the mapping"
        )
    with np.load(directory / "tensors.npz", allow_pickle=False) as tensors:
        if case.get("schema") == "merlin.testgen.finite_row_tiles.v1":
            inputs, bindings = [tensors["lhs"], tensors["rhs"]], [0, 1]
        elif case.get("schema") == "merlin.testgen.finite_row_tiles.v2":
            count = case.get("argument_count")
            if type(count) is not int or count < 1 or count + 1 != len(tensors.files):
                raise ValueError("invalid argument count in the row-tile capsule")
            inputs = [tensors[f"arg{i}"] for i in range(count)]
            bindings = case.get("source_arguments")
        else:
            raise ValueError("unrecognized row-tile capsule")
        if (
            not isinstance(bindings, list)
            or len(bindings) != 2
            or any(type(i) is not int or not 0 <= i < len(inputs) for i in bindings)
            or any(v.dtype != np.float32 or not np.isfinite(v).all() for v in inputs)
        ):
            raise ValueError("row-tile capsule requires two bound finite f32 operands")
        lhs, rhs = (inputs[i] for i in bindings)
        if lhs.shape != (shape[0], k) or rhs.shape != (n, k):
            raise ValueError(
                "row-tile operands differ from the logical projection shape"
            )
        fp8 = [_quantized_bytes(v, recipe) for v in (lhs, rhs)]
        expected = ordered_bf16_words(*fp8)
        if tensors["result_bf16"].dtype != np.uint16 or not np.array_equal(
            tensors["result_bf16"], expected
        ):
            raise ValueError(
                "saved row-tile output differs from the unblocked reference"
            )
    return inputs, fp8, expected


def replay_row_tiles(directory: Path):
    """Check the original SSA, its projected host operands and the generated typed tile program."""
    recipe = json.loads((directory / "recipe.json").read_text())
    inputs, fp8, expected = read_row_tiles(directory, recipe)
    (actual,) = evaluate(ir.parse((directory / "program.mlir").read_text()), inputs)
    np.testing.assert_array_equal(actual.view(np.uint16), expected, strict=True)
    operands = evaluate(ir.parse((directory / "operands.mlir").read_text()), inputs)
    for operand, reference in zip(operands, fp8, strict=True):
        np.testing.assert_array_equal(operand.view(np.uint8), reference, strict=True)
    tile, ctx = load_tile_dialect(directory / "tile.py", (tensor.Tensor,))
    program = Parser(ctx, (directory / "tiles.mlir").read_text()).parse_module()
    program.verify()
    result = evaluate_rows(
        program, tuple(v.tobytes() for v in operands), tile.TileFunctions()
    )
    if result != expected.astype("<u2").tobytes():
        raise ValueError("projected tile output differs from the ordered source golden")
    return expected.size


def freeze_row_tiles(design, module, plan, directory: Path, *, inputs=None):
    """Write a self-contained numerical capsule for a discovered plan and static f32 source."""
    from merlin.compiler.discovery.finite_projection import operand_program

    (directory / "operands.mlir").write_text(
        ir.print_generic(operand_program(module, plan["operand_ops"]))
    )
    (directory / "tiles.mlir").write_text(plan["tile_program"])
    args = ir.entry_function(module).args
    if any(
        not isinstance(v.type, builtin.TensorType)
        or v.type.element_type != builtin.f32
        or any(n < 0 for n in v.type.get_shape())
        for v in args
    ):
        return {
            "status": "unavailable",
            "reason": "input generation requires static f32 tensor arguments",
        }
    if inputs is None:
        rng = np.random.default_rng(0)
        inputs = tuple(
            rng.uniform(-4.0, 4.0, size=v.type.get_shape()).astype(np.float32)
            for v in args
        )
    mapping = plan["mapping"]
    recipe = floating_recipe(design, mapping)
    bound = plan["source_arguments"]
    expected = ordered_bf16_words(*(_quantized_bytes(inputs[i], recipe) for i in bound))
    write_pretty_json(
        directory / "recipe.json",
        dict(recipe, mapping=mapping, design_sha256=design.sha256),
    )
    write_pretty_json(
        directory / "row-tiles.json",
        {
            "schema": "merlin.testgen.finite_row_tiles.v2",
            "logical_mnk": plan["logical_mnk"],
            "source_arguments": bound,
            "argument_count": len(args),
        },
    )
    np.savez(
        directory / "tensors.npz",
        **{f"arg{i}": v for i, v in enumerate(inputs)},
        result_bf16=expected,
    )
    (directory / "tile.py").write_text(virtual_files(design)["dialect/tile/tile.py"])
    return {"status": "replayed", "checked_words": replay_row_tiles(directory)}


def capture_row_tiles(design, mapping: str, directory: Path, *, seed: int, rows: int):
    """Export one logical product; its rows, operands and accumulation are independent of the tile plan."""
    import torch
    from m2m import convert

    recipe = floating_recipe(design, mapping)
    if not recipe or not recipe["transpose_weights"]:
        raise ValueError(
            "row-tile capture needs ordered FP8 matmul with transposed weights"
        )
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    m, n, k = recipe["tile_mnk"]
    if type(rows) is not int or rows <= m:
        raise ValueError("logical rows must exceed the mapping's tile height")

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = _model(recipe)

        def forward(self, lhs, weights):
            return self.block.product(
                self.block.quantize(lhs), self.block.quantize(weights)
            )

    inputs = _inputs(recipe, seed, mnk=(rows, n, k))
    args = tuple(torch.from_numpy(v) for v in inputs)
    exported = torch.export.export(Projection(), args)
    converted = convert(exported, args)
    if converted.opaque_calls:
        raise ValueError(f"opaque calls in row-tile capture: {converted.opaque_calls}")
    report = discover(design, converted.module)
    plans = [
        p for p in report.get("conditional_row_tiles", ()) if p["mapping"] == mapping
    ]
    if len(plans) != 1 or plans[0]["logical_mnk"] != [rows, n, k]:
        raise ValueError("expected a complete row tiling for the logical projection")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        folder = Path(scratch) / "case"
        folder.mkdir()
        torch.export.save(exported, folder / "program.pt2")
        (folder / "program.mlir").write_text(converted.mlir_text)
        write_pretty_json(folder / "candidates.json", report)
        freeze_row_tiles(design, converted.module, plans[0], folder, inputs=inputs)
        with np.load(folder / "tensors.npz", allow_pickle=False) as tensors:
            eager = exported.module()(*args).view(torch.uint16).numpy()
            np.testing.assert_array_equal(eager, tensors["result_bf16"], strict=True)
        folder.rename(directory)
