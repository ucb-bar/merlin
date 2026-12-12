"""Capture a row selection from two ordered products and freeze an independent golden."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.contracts.model import Design
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.testgen.quantization.floating import (
    _inputs,
    _model,
    _quantized_bytes,
    check_bf16_result,
)
from merlin.verification.ordered_fp8 import ordered_bf16_words


def _row_model(recipe, split):
    import torch

    class RowPair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tile = _model(recipe)

        def forward(self, lhs, other_lhs, weights, other_weights=None):
            w = self.tile.quantize(weights)
            v = w if other_weights is None else self.tile.quantize(other_weights)
            left = self.tile.product(self.tile.quantize(lhs), w)
            right = self.tile.product(self.tile.quantize(other_lhs), v)
            return torch.cat((left[-split:], right[: right.shape[0] - split]), dim=0)

    return RowPair()


def row_golden(fp8: list[np.ndarray], split: int) -> np.ndarray:
    """Evaluate the two source products independently, then select their requested rows."""
    if len(fp8) not in (3, 4) or not 0 < split < len(fp8[0]):
        raise ValueError(
            "expected two activations, one or two weights, and an interior row split"
        )
    first = ordered_bf16_words(fp8[0], fp8[2])
    second = ordered_bf16_words(fp8[1], fp8[-1])
    return np.concatenate((first[-split:], second[: len(second) - split]))


def _write_choices(design, plan, folder, fp8, golden):
    """Execute each projected choice with the spec-generated tile interpreter."""
    from xdsl.dialects import tensor
    from xdsl.parser import Parser

    from merlin.contracts.dialects.tile_runner import load_tile_dialect
    from merlin.testgen.eqsat import generate
    from merlin.testgen.eqsat.rows import evaluate_rows

    choices = folder / "choices"
    report = generate(
        design,
        choices,
        mapping=plan["mapping"],
        program=folder / "tiles.mlir",
        rule="tile-rows",
    )
    programs = ["source"]
    if "pack" in plan["alternatives"]:
        if report["status"] != "matched" or report["alternatives"] != [2, 1]:
            raise ValueError("expected the two-call and packed one-call alternatives")
        programs = ["two-tiles", "row-packed"]
    elif report["status"] != "no_matching_region":
        raise ValueError(
            "unexpected row-packing alternative for distinct weight operands"
        )
    tile, context = load_tile_dialect(choices / "tile.py", (tensor.Tensor,))
    operands = tuple(fp8[i].tobytes() for i in plan["source_arguments"])
    for name in programs:
        module = Parser(context, (choices / f"{name}.mlir").read_text()).parse_module()
        module.verify()
        if (
            evaluate_rows(module, operands, tile.TileFunctions())
            != golden.astype("<u2").tobytes()
        ):
            raise ValueError(
                f"{name}: generated tile plan differs from the source golden"
            )
    return {p.name: sha256_file(p) for p in choices.iterdir() if p.is_file()}


def capture_rows(
    design: Design,
    mapping: str,
    out: Path,
    *,
    shared_weights: bool,
    seed: int = 11,
    split: int | None = None,
) -> dict:
    """Generate a PyTorch/model2MLIR case and the conditional plans found in its actual SSA."""
    import torch
    from m2m import convert

    recipe = floating_recipe(design, mapping)
    if not recipe or not recipe["transpose_weights"]:
        raise ValueError(
            "row-pair capture needs an ordered finite product with N by K weights"
        )
    m = recipe["tile_mnk"][0]
    split = m // 2 if split is None else split
    if not 0 < split < m:
        raise ValueError("both products must contribute at least one row")
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    a, w = _inputs(recipe, seed)
    b, v = _inputs(recipe, seed + 1)
    # The first returned row of the second product distinguishes weights even on tiny tiles.
    b[0] = 0
    b[0, 0] = 1
    w[0, 0], v[0, 0] = 1, -1
    inputs = [a, b, w] if shared_weights else [a, b, w, v]
    args = tuple(torch.from_numpy(array) for array in inputs)
    exported = torch.export.export(_row_model(recipe, split), args)
    converted = convert(exported, args)
    if converted.opaque_calls:
        raise ValueError(f"opaque calls in row-pair capture: {converted.opaque_calls}")
    report = discover(design, converted.mlir_text)
    plans = [
        p for p in report.get("conditional_row_plans", ()) if p["mapping"] == mapping
    ]
    if len(plans) != 1:
        raise ValueError(f"expected one conditional row plan, found {len(plans)}")
    (plan,) = plans
    expected_choices = ["source", "pack"] if shared_weights else ["source"]
    if plan["alternatives"] != expected_choices:
        raise ValueError(
            f"row plan exposes {plan['alternatives']}, expected {expected_choices}"
        )
    fp8 = [_quantized_bytes(array, recipe) for array in inputs]
    golden = row_golden(fp8, split)
    if not shared_weights and np.array_equal(golden, row_golden(fp8[:3], split)):
        raise ValueError(
            "distinct weights must distinguish the illegal shared-weight result"
        )
    check_bf16_result(exported, converted.module, inputs, golden)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        folder = Path(scratch) / "case"
        folder.mkdir()
        torch.export.save(exported, folder / "program.pt2")
        (folder / "program.mlir").write_text(converted.mlir_text)
        write_pretty_json(
            folder / "recipe.json",
            dict(recipe, mapping=mapping, design_sha256=design.sha256),
        )
        write_pretty_json(folder / "candidates.json", report)
        (folder / "tiles.mlir").write_text(plan["tile_program"])
        choices = _write_choices(design, plan, folder, fp8, golden)
        np.savez(
            folder / "tensors.npz",
            **{f"arg{i}": a for i, a in enumerate(inputs)},
            **{f"fp8_{i}": a for i, a in enumerate(fp8)},
            result_bf16=golden,
        )
        case = {
            "schema": "merlin.testgen.finite_rows.v1",
            "mapping": mapping,
            "shared_weights": shared_weights,
            "split": split,
            "seed": seed,
            "design_sha256": design.sha256,
            "checked_words": golden.size,
            "files": {
                p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()
            },
            "choices": choices,
        }
        write_pretty_json(folder / "rows.json", case)
        folder.rename(out)
    return case


def read_row_case(directory: Path) -> dict:
    """Check the frozen row-case files before replaying or handing a source to a compiler."""
    case = json.loads((directory / "rows.json").read_text())
    if (
        case.get("schema") != "merlin.testgen.finite_rows.v1"
        or type(case.get("shared_weights")) is not bool
    ):
        raise ValueError("invalid finite row-pair capsule")
    names = (
        "candidates.json",
        "program.mlir",
        "program.pt2",
        "recipe.json",
        "tensors.npz",
        "tiles.mlir",
    )
    if case.get("files") != {name: sha256_file(directory / name) for name in names}:
        raise ValueError("row-pair capsule file hash mismatch")
    if "choices" in case:
        choices = directory / "choices"
        if case["choices"] != {
            p.name: sha256_file(p) for p in choices.iterdir() if p.is_file()
        }:
            raise ValueError("row-pair alternative file hash mismatch")
    return case


def read_row_inputs(directory: Path, recipe: dict):
    """Validate all carriers against the original f32 tensors, including rows omitted by packing."""
    case = read_row_case(directory)
    if (
        case["design_sha256"] != recipe["design_sha256"]
        or case["mapping"] != recipe["mapping"]
    ):
        raise ValueError("row-pair capsule targets a different design or mapping")
    m, n, k = recipe["tile_mnk"]
    count = 3 if case["shared_weights"] else 4
    with np.load(directory / "tensors.npz", allow_pickle=False) as tensors:
        inputs = [tensors[f"arg{i}"] for i in range(count)]
        fp8 = []
        for i, array in enumerate(inputs):
            shape = (m if i < 2 else n, k)
            if (
                array.shape != shape
                or array.dtype != np.float32
                or not np.isfinite(array).all()
            ):
                raise ValueError(
                    f"row operand {i} must be a finite f32 tensor of shape {shape}"
                )
            encoded = _quantized_bytes(array, recipe)
            saved = tensors[f"fp8_{i}"]
            if saved.dtype != np.uint8 or not np.array_equal(saved, encoded):
                raise ValueError(
                    f"row operand {i} differs from its independent FP8 conversion"
                )
            fp8.append(encoded)
        expected = row_golden(fp8, case["split"])
        saved = tensors["result_bf16"]
        if saved.dtype != np.uint16 or not np.array_equal(saved, expected):
            raise ValueError(
                "saved row-pair golden differs from the independent ordered product"
            )
    return case, inputs, fp8, expected


def replay_rows(directory: Path) -> None:
    """Check the serialized export, imported program, quantized operands and whole-result golden."""
    import torch
    from m2m import convert

    recipe = json.loads((directory / "recipe.json").read_text())
    _, inputs, _, expected = read_row_inputs(directory, recipe)
    args = tuple(torch.from_numpy(array) for array in inputs)
    exported = torch.export.load(directory / "program.pt2")
    source = (directory / "program.mlir").read_text()
    converted = convert(exported, args)
    if converted.mlir_text != source:
        raise ValueError(
            "saved PyTorch export differs from the recorded model2MLIR program"
        )
    check_bf16_result(exported, converted.module, inputs, expected)
