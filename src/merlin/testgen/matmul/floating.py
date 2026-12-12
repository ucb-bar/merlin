"""Generate the declared FP8 matrix workload with ordered BF16 accumulation and FP32 readout."""

import json
from pathlib import Path

import numpy as np

from merlin.common.digest import write_pretty_json
from merlin.contracts.model import Design
from merlin.contracts.numerics.recipes import widened_product_recipe
from merlin.testgen.capture import capture_program, reimport_program
from merlin.verification.ordered_fp8 import ordered_bf16_words


def declared_recipe(design: Design, case: dict) -> dict | None:
    """Identify the finite raw operand and exact widening contracts required by this generator."""
    if case["input_bound"] is not None or case["name"] in design.application.get(
        "reference_kernels", {}
    ):
        return None
    return widened_product_recipe(design, case["mapping"])


def matrix_cases(design: Design, mapping: str):
    """Keep declared applications and isolate each missing multicolumn or reduction tail."""
    from merlin.compiler.discovery.finite_matrix import matrix_dispatch

    shapes = set()
    template = None
    for i, case in enumerate(design.application.get("matmuls", ())):
        if case["mapping"] != mapping or not declared_recipe(design, case):
            continue
        shapes.add((case["m"], case["n"], case["k"]))
        template = case
        yield str(i), case, {"application_case": case["name"]}
    if template is None:
        return
    m, n, k = design.software["mappings"][mapping]["tile"]
    for boundary, shape in (
        ("column-tail", (m, n + 1, k)),
        ("reduction-tail", (m, n, k + 1)),
    ):
        if shape in shapes or not matrix_dispatch(design, mapping, shape):
            continue
        rows, cols, depth = shape
        case = dict(template, name=boundary, m=rows, n=cols, k=depth)
        yield boundary, case, {"boundary": boundary}


def _wide_operands(m, n, k, seed, exponent_range):
    """Shuffle complete finite-normal codebooks before repeating any pattern."""
    low, high = exponent_range
    magnitudes = np.arange(low << 3, (high + 1) << 3, dtype=np.uint8)
    domain = np.concatenate((magnitudes, magnitudes | 0x80))
    rng = np.random.default_rng(seed)

    def panel(rows):
        # Balance the domain even for very short panels, without repeating rows.
        codes = np.resize(rng.permutation(domain), rows * k)
        rng.shuffle(codes)
        return codes.reshape(rows, k)

    return panel(m), panel(n)


def _panel_comparison(lhs, weights, tile_k, expected):
    """Count changed BF16 words when a K dispatch starts a fresh accumulator."""
    import ml_dtypes

    k = lhs.shape[1]
    if not 0 < tile_k < k:
        raise ValueError("a K continuation requires more than one reduction panel")
    partial_sum = np.zeros(expected.shape, dtype=ml_dtypes.bfloat16)
    for start in range(0, k, tile_k):
        panel = slice(start, start + tile_k)
        partial = ordered_bf16_words(lhs[:, panel], weights[:, panel])
        partial_sum = (
            partial_sum.astype(np.float32) + partial.view(ml_dtypes.bfloat16)
        ).astype(ml_dtypes.bfloat16)
    return {
        "tile_k": tile_k,
        "panels": (k + tile_k - 1) // tile_k,
        "reset_mismatched_words": int(np.count_nonzero(partial != expected)),
        "sum_of_partials_mismatched_words": int(
            np.count_nonzero(partial_sum.view(np.uint16) != expected)
        ),
    }


def _dispatch_controls(lhs, weights, tile_mnk, expected):
    """Measure sensitivity to missing panels, stale weights and misplaced output tiles."""
    m, n, k = tile_mnk
    rows, cols = expected.shape
    controls = {"tile_mnk": list(tile_mnk)}
    if lhs.shape[1] > k:
        # Omit the final panel, including the one-term continuation boundary.
        end = (lhs.shape[1] - 1) // k * k
        skipped = ordered_bf16_words(lhs[:, :end], weights[:, :end])
        controls["skipped_panel"] = int(np.count_nonzero(skipped != expected))
    if cols > n:
        stale = expected[:, np.arange(cols) % n]
        controls["stale_weights"] = int(np.count_nonzero(stale != expected))
    if rows > m or cols > n:
        misplaced = (
            np.roll(expected, m, axis=0) if rows > m else np.roll(expected, n, axis=1)
        )
        controls["misplaced_output"] = int(np.count_nonzero(misplaced != expected))
    return controls


def read_declared(directory: Path, *, design=None, plan=None):
    """Validate the original FP8 inputs and all widened result bits without using a compiler."""
    import ml_dtypes

    record = json.loads((directory / "test.json").read_text())
    case = record["case"]
    m, k, n = (case[key] for key in ("m", "k", "n"))
    if design is not None and record["design_sha256"] != design.sha256:
        raise ValueError("declared matrix does not match the selected design")
    if plan is not None and (
        plan["mapping"] != case["mapping"] or plan["logical_mnk"] != [m, n, k]
    ):
        raise ValueError("declared matrix does not match the discovered source")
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
        raw = operand.view(np.uint8)
        if np.any(((raw & 0x78) == 0) & ((raw & 7) != 0)):
            raise ValueError(f"{name} contains subnormal FP8 values")
        arrays.append(operand)
    a, b = arrays
    lhs, weights = a.view(np.uint8), b.T.view(np.uint8)
    words = ordered_bf16_words(lhs, weights)
    if "k_continuation" in record["checks"]:
        saved = record["checks"]["k_continuation"]
        if _panel_comparison(lhs, weights, saved["tile_k"], words) != saved:
            raise ValueError("K continuation comparison differs from the saved inputs")
    if "dispatch_controls" in record["checks"]:
        saved = record["checks"]["dispatch_controls"]
        if _dispatch_controls(lhs, weights, saved["tile_mnk"], words) != saved:
            raise ValueError("dispatch controls differ from the saved inputs")
    expected = words.astype(np.uint32) << 16
    np.testing.assert_array_equal(
        np.asarray(record["expected"], np.float64).view(np.uint64),
        expected.view(np.float32).astype(np.float64).view(np.uint64),
        strict=True,
    )
    return record, arrays, words


def check_widened(actual: np.ndarray, words: np.ndarray) -> None:
    """Require exact FP32 widening of every logical BF16 word, including signed zero."""
    if actual.dtype != np.float32 or not np.array_equal(
        actual.view(np.uint32), words.astype(np.uint32) << 16
    ):
        raise ValueError("FP32 matrix differs from the independent BF16 golden")


def replay_declared(directory: Path) -> int:
    """Check the serialized FP8 source and its imported IR against every independent FP32 result bit."""
    import torch

    from merlin.verification.reference import evaluate

    _, arrays, words = read_declared(directory)
    args = tuple(
        torch.from_numpy(x.view(np.uint8)).view(torch.float8_e4m3fn) for x in arrays
    )
    program, module = reimport_program(directory, args)
    check_widened(program.module()(*args).numpy(), words)
    (actual,) = evaluate(module, arrays)
    check_widened(actual, words)
    return words.size


def write_declared(
    design: Design,
    case: dict,
    directory: Path,
    *,
    max_elements: int = 1_000_000,
    max_macs: int = 1 << 27,
    max_steps: int = 1024,
) -> None:
    """Capture an ordered product subject to storage, MAC and unrolled graph budgets."""
    recipe = declared_recipe(design, case)
    if recipe is None:
        raise ValueError(
            "expected an ordered FP8/BF16 mapping with declared exact FP32 widening"
        )
    m, k, n = (case[key] for key in ("m", "k", "n"))
    # Only the current accumulator and temporaries survive a step. Export still
    # unrolls one block per K, even for a skinny matrix with a small MAC count.
    for name, cost, limit in (
        ("element", m * k + k * n + m * n, max_elements),
        ("MAC", m * n * k, max_macs),
        ("unrolled step", k, max_steps),
    ):
        if type(limit) is not int or limit < 1 or cost > limit:
            raise ValueError(
                f"declared matrix exceeds the {name} budget ({cost} required, limit {limit})"
            )
    try:
        import ml_dtypes
        import torch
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
    words = ordered_bf16_words(a, w)
    expected = (words.astype(np.uint32) << 16).view(np.float32)
    checks = {
        "numerical": "ordered_bf16_widened_to_fp32",
        "device_execution": "not_checked",
        "dispatch_controls": _dispatch_controls(a, w, recipe["tile_mnk"], words),
    }
    tile_k = recipe["tile_mnk"][2]
    if k > tile_k:
        checks["k_continuation"] = _panel_comparison(a, w, tile_k, words)
    with capture_program(directory, Matrix(), args) as (folder, _, _):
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
                "checks": checks,
            },
        )
        replay_declared(folder)
