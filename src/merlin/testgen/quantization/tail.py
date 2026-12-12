"""Capture a logical matrix tail, including both the input padding and result crop."""

import json
from pathlib import Path

import numpy as np

from merlin.common.digest import write_pretty_json
from merlin.compiler.discovery import discover
from merlin.contracts.model import Design
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.testgen.capture import capture_program, reimport_program
from merlin.testgen.quantization.floating import (
    _model,
    _quantized_bytes,
    check_bf16_result,
)
from merlin.verification.ordered_fp8 import ordered_bf16_words


def read_tail(
    directory: Path, recipe: dict
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Verify the frozen operand bytes and result against the unpadded logical inputs."""
    case = json.loads((directory / "tail.json").read_text())
    if case.get("schema") != "merlin.testgen.finite_tail.v1":
        raise ValueError("unrecognized logical tail capsule")
    m, n, k = case["logical_mnk"]
    tm, tn, tk = recipe["tile_mnk"]
    if not (0 < m <= tm and 0 < n <= tn and 0 < k <= tk and (m < tm or n < tn)):
        raise ValueError("expected a cropped output fitting in one finite tile")
    with np.load(directory / "tensors.npz", allow_pickle=False) as tensors:
        inputs = [tensors["lhs"], tensors["rhs"]]
        for array, shape in zip(inputs, ((m, k), (n, k)), strict=True):
            if (
                array.shape != shape
                or array.dtype != np.float32
                or not np.isfinite(array).all()
            ):
                raise ValueError(
                    "tail inputs differ from the logical finite f32 signature"
                )
        a, w = (_quantized_bytes(value, recipe) for value in inputs)
        golden = ordered_bf16_words(a, w)
        if tensors["result_bf16"].dtype != np.uint16 or not np.array_equal(
            tensors["result_bf16"], golden
        ):
            raise ValueError("saved tail output differs from the unpadded reference")
        padded = [
            np.pad(a, ((0, tm - m), (0, tk - k))),
            np.pad(w, ((0, tn - n), (0, tk - k))),
        ]
        for name, value in zip(("lhs_fp8", "rhs_fp8"), padded, strict=True):
            if tensors[name].dtype != np.uint8 or not np.array_equal(
                tensors[name], value
            ):
                raise ValueError(
                    f"{name} differs from the independent zero-padded tile"
                )
    return inputs, padded, golden


def replay_tail(directory: Path) -> None:
    """Reimport the exported tail and compare the complete logical output with its golden."""
    import torch

    recipe = json.loads((directory / "recipe.json").read_text())
    inputs, _, golden = read_tail(directory, recipe)
    args = tuple(torch.from_numpy(v) for v in inputs)
    exported, module = reimport_program(directory, args)
    check_bf16_result(exported, module, inputs, golden)


def capture_tail(
    design: Design, mapping: str, directory: Path, lhs: np.ndarray, rhs: np.ndarray
) -> dict:
    """Capture finite logical A[M,K] and B[K,N] fitting inside one N-by-K weight tile."""
    import torch

    recipe = floating_recipe(design, mapping)
    if not recipe or not recipe["transpose_weights"]:
        raise ValueError(
            "tail capture requires an ordered finite tile with N by K weights"
        )
    tm, tn, tk = recipe["tile_mnk"]
    if any(
        x.ndim != 2 or x.dtype != np.float32 or not np.isfinite(x).all()
        for x in (lhs, rhs)
    ):
        raise ValueError("expected two finite f32 matrices")
    m, k = lhs.shape
    rk, n = rhs.shape
    if not (
        rk == k and 0 < m <= tm and 0 < n <= tn and 0 < k <= tk and (m < tm or n < tn)
    ):
        raise ValueError(
            "a single-tile tail needs compatible inputs and a cropped output"
        )

    class Tail(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tile = _model(recipe)

        def forward(self, lhs, weights):
            pad = torch.ops.aten.constant_pad_nd.default
            a = self.tile.quantize(pad(lhs, [0, tk - k, 0, tm - m], 0.0))
            w = self.tile.quantize(pad(weights, [0, tk - k, 0, tn - n], 0.0))
            return self.tile.product(a, w)[:m, :n]

    inputs = (np.ascontiguousarray(lhs), np.ascontiguousarray(rhs.T))
    args = tuple(torch.from_numpy(v) for v in inputs)
    with capture_program(directory, Tail(), args) as (folder, exported, module):
        report = discover(design, module)
        plans = [
            p
            for p in report.get("conditional_tile_slices", ())
            if p["mapping"] == mapping
        ]
        if len(plans) != 1 or plans[0]["result_shape"] != [m, n]:
            raise ValueError(
                f"expected a single tile producing the logical {m} by {n} output"
            )
        a, w = (_quantized_bytes(value, recipe) for value in inputs)
        result = ordered_bf16_words(a, w)
        check_bf16_result(exported, module, inputs, result)
        write_pretty_json(
            folder / "recipe.json",
            dict(recipe, mapping=mapping, design_sha256=design.sha256),
        )
        write_pretty_json(folder / "candidates.json", report)
        np.savez(
            folder / "tensors.npz",
            lhs=inputs[0],
            rhs=inputs[1],
            lhs_fp8=np.pad(a, ((0, tm - m), (0, tk - k))),
            rhs_fp8=np.pad(w, ((0, tn - n), (0, tk - k))),
            result_bf16=result,
        )
        case = {"schema": "merlin.testgen.finite_tail.v1", "logical_mnk": [m, n, k]}
        write_pretty_json(folder / "tail.json", case)
    return case
