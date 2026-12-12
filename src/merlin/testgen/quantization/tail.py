"""Capture a logical matrix tail, including both the input padding and result crop."""

import json
from pathlib import Path

import numpy as np

from merlin.common.digest import write_pretty_json
from merlin.contracts.model import Design
from merlin.testgen.capture import capture_program
from merlin.testgen.quantization.floating import (
    _model,
    _quantized_bytes,
    capsule_recipe,
    check_bf16_result,
    record_projection,
    replay_bf16,
    require_operand,
)
from merlin.verification.numerical import require_exact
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
            require_operand(array, shape, "tail")
        a, w = (_quantized_bytes(value, recipe) for value in inputs)
        golden = ordered_bf16_words(a, w)
        require_exact(
            tensors["result_bf16"],
            golden,
            "saved tail output differs from the unpadded reference",
        )
        padded = [
            np.pad(a, ((0, tm - m), (0, tk - k))),
            np.pad(w, ((0, tn - n), (0, tk - k))),
        ]
        for name, value in zip(("lhs_fp8", "rhs_fp8"), padded, strict=True):
            require_exact(
                tensors[name],
                value,
                f"{name} differs from the independent zero-padded tile",
            )
    return inputs, padded, golden


def replay_tail(directory: Path) -> None:
    """Reimport the exported tail and compare the complete logical output with its golden."""
    recipe = json.loads((directory / "recipe.json").read_text())
    inputs, _, golden = read_tail(directory, recipe)
    replay_bf16(directory, inputs, golden)


def capture_tail(
    design: Design, mapping: str, directory: Path, lhs: np.ndarray, rhs: np.ndarray
) -> dict:
    """Capture finite logical A[M,K] and B[K,N] fitting inside one N-by-K weight tile."""
    import torch

    recipe = capsule_recipe(design, mapping, transposed=True)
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
        plan = record_projection(
            design, module, folder, mapping, "conditional_tile_slices"
        )
        if plan["result_shape"] != [m, n]:
            raise ValueError(
                f"expected a single tile producing the logical {m} by {n} output"
            )
        a, w = (_quantized_bytes(value, recipe) for value in inputs)
        result = ordered_bf16_words(a, w)
        check_bf16_result(exported, module, inputs, result)
        write_pretty_json(folder / "recipe.json", recipe)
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
