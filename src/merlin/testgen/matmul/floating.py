"""Generate the declared FP8 matrix workload with ordered BF16 accumulation and FP32 readout.

The finite-normal stimulus is adapted from examples/atlas/target/probe_native_numerics.py
(wide_exponents) at merlin-full-model e7df771e8. Copyright 2025-2026 UC Berkeley
Architecture Research (UCB-BAR), Apache-2.0.
"""

import json
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.common.digest import write_pretty_json
from merlin.contracts.model import Design
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.verification.ordered_fp8 import ordered_bf16_words


def declared_recipe(design: Design, case: dict) -> dict | None:
    """Identify the finite raw operand and exact widening contracts required by this generator."""
    mapping = case["mapping"]
    recipe = floating_recipe(design, mapping)
    if (
        not recipe
        or case["input_bound"] is not None
        or case["name"] in design.application.get("reference_kernels", {})
    ):
        return None
    result = design.software["mappings"][mapping]["result"]
    contract = (
        design.reduction_policy(mapping)
        .get("conversion_contract", {})
        .get("bf16_readout")
    )
    if (
        result.get("application") != {"dtype": "fp32.raw", "bits": 32}
        or result.get("conversion") != "lib.numerics.e4m3.widen_bf16"
        or contract
        != {"result": "fp32.raw", "rule": "preserve BF16 bits in FP32 bits 31:16"}
    ):
        return None
    return recipe


def _wide_operands(m, n, k, seed, exponent_range):
    low, high = exponent_range
    span = high - low + 1
    seed %= lcm(8, span)
    i, t = np.ogrid[:m, :k]
    j, u = np.ogrid[:n, :k]
    # Preserve the donor's two different raw row-major panel patterns at seed zero.
    lhs = (
        ((i + 2 * t + seed) % 2 << 7)
        | ((low + (i + 3 * t + seed) % span) << 3)
        | (i + t + seed) % 8
    )
    weights = (
        ((2 * j + u + 1 + seed) % 2 << 7)
        | ((low + (5 * j + u + seed) % span) << 3)
        | (3 * j + u + seed) % 8
    )
    return lhs.astype(np.uint8), weights.astype(np.uint8)


def replay_declared(directory: Path) -> int:
    """Check the serialized FP8 source and its imported IR against every independent FP32 result bit."""
    import ml_dtypes
    import torch
    from m2m import convert

    from merlin.verification.reference import evaluate

    record = json.loads((directory / "test.json").read_text())
    case = record["case"]
    m, k, n = (case[key] for key in ("m", "k", "n"))
    arrays = []
    for name, shape in (("lhs", (m, k)), ("rhs", (k, n))):
        saved = np.asarray(record["inputs"][name], dtype=np.float64)
        operand = saved.astype(ml_dtypes.float8_e4m3fn)
        if operand.shape != shape or not np.array_equal(
            operand.astype(np.float64), saved
        ):
            raise ValueError(
                f"{name} must contain exactly representable FP8 values with shape {shape}"
            )
        arrays.append(operand)
    a, b = arrays
    words = ordered_bf16_words(a.view(np.uint8), b.T.view(np.uint8))
    expected = words.astype(np.uint32) << 16
    np.testing.assert_array_equal(
        np.asarray(record["expected"], np.float32).view(np.uint32),
        expected,
        strict=True,
    )
    args = tuple(
        torch.from_numpy(x.view(np.uint8)).view(torch.float8_e4m3fn) for x in arrays
    )
    program = torch.export.load(directory / "program.pt2")
    actual = program.module()(*args).numpy()
    if actual.dtype != np.float32:
        raise ValueError("exported matrix must return FP32")
    np.testing.assert_array_equal(actual.view(np.uint32), expected, strict=True)
    converted = convert(program, args)
    if (
        converted.opaque_calls
        or converted.mlir_text != (directory / "program.mlir").read_text()
    ):
        raise ValueError("matrix export differs from the frozen frontend program")
    (actual,) = evaluate(converted.module, arrays)
    if actual.dtype != np.float32:
        raise ValueError("imported matrix must return FP32")
    np.testing.assert_array_equal(actual.view(np.uint32), expected, strict=True)
    return words.size


def write_declared(
    design: Design, case: dict, directory: Path, *, max_elements: int = 1_000_000
) -> None:
    """Publish a source-level matrix reference for a declared workload without selecting a device schedule."""
    recipe = declared_recipe(design, case)
    if recipe is None:
        raise ValueError(
            "expected an ordered FP8/BF16 mapping with declared exact FP32 widening"
        )
    m, k, n = (case[key] for key in ("m", "k", "n"))
    if (
        type(max_elements) is not int
        or max_elements < 1
        # The captured recurrence materializes an M by N intermediate at each K step.
        or m * k + k * n + m * n * (k + 1) > max_elements
    ):
        raise ValueError("declared matrix exceeds the test generator's element budget")
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    try:
        import ml_dtypes
        import torch
        from m2m import convert
    except ImportError as exc:
        raise ValueError(
            "floating matrix generation requires PyTorch, model2MLIR and ml_dtypes"
        ) from exc
    from merlin.testgen.quantization.floating import _model

    class Matrix(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dot = _model(recipe)

        def forward(self, lhs, rhs):
            weights = rhs.T if recipe["transpose_weights"] else rhs
            return self.dot.product(lhs, weights).float()

    a, w = _wide_operands(m, n, k, case["seed"], recipe["exponent_range"])
    arrays = [a, np.ascontiguousarray(w.T)]
    args = tuple(torch.from_numpy(x).view(torch.float8_e4m3fn) for x in arrays)
    exported = torch.export.export(Matrix(), args)
    converted = convert(exported, args)
    if converted.opaque_calls:
        raise ValueError(
            f"opaque calls in declared matrix capture: {converted.opaque_calls}"
        )
    expected = (ordered_bf16_words(a, w).astype(np.uint32) << 16).view(np.float32)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        folder = Path(scratch) / "case"
        folder.mkdir()
        torch.export.save(exported, folder / "program.pt2")
        (folder / "program.mlir").write_text(converted.mlir_text)
        write_pretty_json(
            folder / "test.json",
            {
                "schema": "merlin.design_test",
                "case": dict(case),
                "design_sha256": design.sha256,
                "inputs": {
                    key: x.view(ml_dtypes.float8_e4m3fn).astype(np.float32).tolist()
                    for key, x in zip(("lhs", "rhs"), arrays, strict=True)
                },
                "expected": expected.tolist(),
                "source_hashes": dict(design.source_hashes),
                "checks": {
                    "numerical": "ordered_bf16_widened_to_fp32",
                    "device_execution": "not_checked",
                },
            },
        )
        replay_declared(folder)
        folder.rename(directory)
