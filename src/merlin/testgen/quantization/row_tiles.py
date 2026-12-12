"""Generate a whole ordered projection from a mapping's row geometry."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.common.digest import write_pretty_json
from merlin.compiler.discovery import discover
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.verification.ordered_fp8 import ordered_bf16_words

from .floating import _inputs, _model, _quantized_bytes, check_bf16_result


def read_row_tiles(directory: Path, recipe: dict):
    """Recompute the full, unsplit output from the finite logical inputs."""
    case = json.loads((directory / "row-tiles.json").read_text())
    m, n, k = recipe["tile_mnk"]
    shape = case.get("logical_mnk")
    if (
        case.get("schema") != "merlin.testgen.finite_row_tiles.v1"
        or not isinstance(shape, list)
        or len(shape) != 3
        or type(shape[0]) is not int
        or shape[0] <= m
        or shape[1:] != [n, k]
    ):
        raise ValueError(
            "expected a row-tiled projection with the declared output width and reduction length"
        )
    height = shape[0]
    with np.load(directory / "tensors.npz", allow_pickle=False) as tensors:
        inputs = [tensors["lhs"], tensors["rhs"]]
        for value, shape in zip(inputs, ((height, k), (n, k)), strict=True):
            if (
                value.shape != shape
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(
                    "row-tile capsule requires finite f32 operands with the logical shape"
                )
        fp8 = [_quantized_bytes(v, recipe) for v in inputs]
        expected = ordered_bf16_words(*fp8)
        if tensors["result_bf16"].dtype != np.uint16 or not np.array_equal(
            tensors["result_bf16"], expected
        ):
            raise ValueError(
                "saved row-tile output differs from the unblocked reference"
            )
    return inputs, fp8, expected


def capture_row_tiles(design, mapping: str, directory: Path, *, seed: int, rows: int):
    """Export one logical product, keeping the source and reference independent of row tiling."""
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
    logical = [rows, n, k]
    logical_recipe = dict(recipe, tile_mnk=logical)

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = _model(recipe)

        def forward(self, lhs, weights):
            return self.block.product(
                self.block.quantize(lhs), self.block.quantize(weights)
            )

    inputs = _inputs(logical_recipe, seed)
    args = tuple(torch.from_numpy(v) for v in inputs)
    exported = torch.export.export(Projection(), args)
    converted = convert(exported, args)
    if converted.opaque_calls:
        raise ValueError(f"opaque calls in row-tile capture: {converted.opaque_calls}")
    report = discover(design, converted.module)
    plans = [
        p for p in report.get("conditional_row_tiles", ()) if p["mapping"] == mapping
    ]
    if len(plans) != 1 or plans[0]["logical_mnk"] != logical:
        raise ValueError("expected a complete row tiling for the logical projection")
    expected = ordered_bf16_words(*(_quantized_bytes(v, recipe) for v in inputs))
    check_bf16_result(exported, converted.module, inputs, expected)

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        folder = Path(scratch) / "case"
        folder.mkdir()
        torch.export.save(exported, folder / "program.pt2")
        (folder / "program.mlir").write_text(converted.mlir_text)
        write_pretty_json(folder / "candidates.json", report)
        write_pretty_json(
            folder / "recipe.json",
            dict(recipe, mapping=mapping, design_sha256=design.sha256),
        )
        write_pretty_json(
            folder / "row-tiles.json",
            {"schema": "merlin.testgen.finite_row_tiles.v1", "logical_mnk": logical},
        )
        np.savez(
            folder / "tensors.npz", lhs=inputs[0], rhs=inputs[1], result_bf16=expected
        )
        folder.rename(directory)
