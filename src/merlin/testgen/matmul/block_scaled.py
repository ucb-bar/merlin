"""Block-scaled FP8 matrix tests: raw codes, declared BF16 golden bits and typed MLIR.

The golden comes from ``merlin.verification.block_scaled``. This module draws inputs, writes
the program and checks the golden against the exact mathematical product of the same codes
with an error bound derived from the declared precisions (it shares no arithmetic with the
evaluator). Run ``python -m merlin.testgen.matmul.block_scaled SPEC --out DIR`` to write the
first-example suite: a basic case, a K tail, operand and scale boundaries and domain refusals.
"""

from __future__ import annotations

from bisect import bisect_left
from fractions import Fraction
import math
from operator import mul
import random

from merlin.verification.block_scaled import INTERPRETATION, OutsideDomain, project, resolve

E4M3_NAN = 0x7F


def _e4m3_value(code: int) -> Fraction:
    """Exact value of a finite E4M3FN code, written from the format definition."""
    sign = -1 if code & 0x80 else 1
    field, fraction = (code >> 3) & 15, code & 7
    if field == 0:
        return sign * Fraction(fraction, 512)
    return sign * Fraction(8 + fraction, 8) * Fraction(2) ** (field - 7)


_POSITIVE = [(_e4m3_value(code), code) for code in range(0x7F)]


def _encode_e4m3(value: float) -> int:
    """Nearest-even E4M3FN code, saturating at 448 (input generation only)."""
    x = Fraction(value)
    sign = 0x80 if x < 0 else 0
    x = abs(x)
    keys = [v for v, _ in _POSITIVE]
    index = bisect_left(keys, x)
    if index >= len(keys):
        return sign | 0x7E
    if keys[index] == x or index == 0:
        return sign | _POSITIVE[index][1]
    below, above = _POSITIVE[index - 1], _POSITIVE[index]
    lower, upper = x - below[0], above[0] - x
    pick = below if lower < upper or (lower == upper and below[1] % 2 == 0) else above
    return sign | pick[1]


def _encode_scale(values, scale: dict) -> int:
    """The declared E8M0 rule: floor(log2(max(minimum_absmax, max|v|))) - shift + bias, in [0, 254]."""
    if any(not math.isfinite(v) for v in values):
        return scale["nonfinite_code"]
    peak = max(scale["minimum_absmax"], max(abs(v) for v in values))
    exponent = math.frexp(peak)[1] - 1 - scale["exponent_shift"]
    return min(scale["nonfinite_code"] - 1, max(0, exponent + scale["bias"]))


def draw_operands(design, mapping: str, m: int, k: int, n: int, seed: int):
    """Seeded Gaussian values with per-block magnitudes, encoded by the declared E8M0 rule."""
    scale = design.reduction_policy(mapping)["operand_scale"]
    block = scale["elements"]
    rng = random.Random(seed)
    blocks = -(-k // block)
    lhs, lhs_scales = [[0] * k for _ in range(m)], [[0] * m for _ in range(blocks)]
    rhs, rhs_scales = [[0] * n for _ in range(k)], [[0] * n for _ in range(blocks)]
    for b in range(blocks):
        span = range(b * block, min(k, (b + 1) * block))
        for row in range(m):
            magnitude = 2.0 ** rng.randint(-8, 8)
            values = [rng.gauss(0.0, 1.0) * magnitude for _ in span]
            code = lhs_scales[b][row] = _encode_scale(values, scale)
            for index, value in zip(span, values):
                lhs[row][index] = _encode_e4m3(value / 2.0 ** (code - scale["bias"]))
        for column in range(n):
            magnitude = 2.0 ** rng.randint(-8, 8)
            values = [rng.gauss(0.0, 1.0) * magnitude for _ in span]
            code = rhs_scales[b][column] = _encode_scale(values, scale)
            for index, value in zip(span, values):
                rhs[index][column] = _encode_e4m3(value / 2.0 ** (code - scale["bias"]))
    return lhs, lhs_scales, rhs, rhs_scales


def _bf16_value(bits: int) -> Fraction:
    sign = -1 if bits & 0x8000 else 1
    field, fraction = (bits >> 7) & 0xFF, bits & 0x7F
    if field == 0:
        return sign * Fraction(fraction) * Fraction(2) ** -133
    return sign * Fraction(128 + fraction) * Fraction(2) ** (field - 134)


def mathematical_check(arithmetic, lhs, lhs_scales, rhs, rhs_scales, expected) -> dict:
    """Compare the golden with the exact product of the decoded codes under a derived bound.

    Per tile, truncation leaves relative error below 2**-f, each lane rounding at most
    u = 2**-(m+1) relative plus half a subnormal step, and the BF16 scaling and tile
    accumulation at most 2**-8 relative plus 2**-134. Unrolling the lane recurrence gives
    |tile error| <= c1 * sum|products| + c2, so every element has an explicit bound.
    """
    t = 2.0 ** -arithmetic.product_fraction_bits
    lane_u = [2.0 ** -(m + 1) for _, m in arithmetic.lanes]
    lane_eta = [2.0 ** ((2 - (1 << (e - 1))) - m - 1) for e, m in arithmetic.lanes]
    growth = math.prod(1 + u for u in lane_u)
    widest = max(lane_u)
    c1 = growth * ((1 + widest) * (t + widest * (1 + t)) + sum(lane_u))
    c2 = growth * sum((2 + u) * eta for u, eta in zip(lane_u, lane_eta))
    ub, eta_b = 2.0 ** -8, 2.0 ** -134
    m, k, n = len(lhs), len(lhs[0]), len(rhs[0])
    a_rows = [[int(_e4m3_value(c) * 512) for c in row] for row in lhs]
    b_cols = [[int(_e4m3_value(rhs[r][c]) * 512) for r in range(k)] for c in range(n)]
    tiles = [(s, min(s + arithmetic.tile_k, k), s // arithmetic.scale_block) for s in range(0, k, arithmetic.tile_k)]
    bias = arithmetic.scale_bias
    worst, within, diff2, ref2, dot, out2 = 0.0, True, 0.0, 0.0, 0.0, 0.0
    for i in range(m):
        for j in range(n):
            exact, bound, magnitude = Fraction(0), 0.0, 0.0
            for start, stop, block in tiles:
                a, b = a_rows[i][start:stop], b_cols[j][start:stop]
                power = lhs_scales[block][i] + rhs_scales[block][j] - 2 * bias - 18
                exact += Fraction(sum(map(mul, a, b))) * Fraction(2) ** power
                s = 2.0 ** power
                total = sum(abs(x * y) for x, y in zip(a, b)) * s
                tile = c1 * total + c2 * 2.0 ** (power + 18)
                tile += ub * (total + tile) + eta_b
                magnitude += total
                bound += tile + ub * (magnitude + bound + tile) + eta_b
            bound *= 1 + 2.0 ** -30  # margin for the floating-point evaluation of the bound itself
            golden = _bf16_value(expected[i][j])
            error = abs(float(golden - exact))
            within &= error <= bound
            worst = max(worst, error / bound if bound else 0.0)
            g, x = float(golden), float(exact)
            diff2 += (g - x) ** 2
            ref2 += x * x
            out2 += g * g
            dot += g * x
    return {
        "policy": "golden within the declared-precision error bound of the exact block-scaled product",
        "bound": {"tile": "c1 * sum|a*b| + c2 in tile units", "c1": c1, "c2": c2,
                  "bf16_relative": ub, "bf16_absolute": eta_b},
        "within_bound": within, "largest_error_over_bound": worst,
        "screening": {"relative_frobenius_error": math.sqrt(diff2 / ref2) if ref2 else 0.0,
                      "cosine_similarity": dot / math.sqrt(ref2 * out2) if ref2 and out2 else 1.0},
    }


def program(m: int, k: int, n: int, block: int) -> str:
    """The block-scaled product in upstream MLIR: decode, scale, multiply and accumulate in f32."""
    g = -(-k // block)
    a, sa = f"tensor<{m}x{k}xf8E4M3FN>", f"tensor<{g}x{m}xf8E8M0FNU>"
    b, sb = f"tensor<{k}x{n}xf8E4M3FN>", f"tensor<{g}x{n}xf8E8M0FNU>"
    acc, out = f"tensor<{m}x{n}xf32>", f"tensor<{m}x{n}xbf16>"
    return f'''module {{
  func.func @forward(%lhs: {a}, %lhs_scales: {sa}, %rhs: {b}, %rhs_scales: {sb}) -> {out} {{
    %zero = arith.constant 0.000000e+00 : f32
    %empty = tensor.empty() : {acc}
    %initial = linalg.fill ins(%zero : f32) outs(%empty : {acc}) -> {acc}
    %sum = linalg.generic {{
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k floordiv {block}, m)>,
                       affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (k floordiv {block}, n)>,
                       affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"]
    }} ins(%lhs, %lhs_scales, %rhs, %rhs_scales : {a}, {sa}, {b}, {sb}) outs(%initial : {acc}) {{
    ^bb0(%x: f8E4M3FN, %sx: f8E8M0FNU, %y: f8E4M3FN, %sy: f8E8M0FNU, %partial: f32):
      %xf = arith.extf %x : f8E4M3FN to f32
      %sxf = arith.extf %sx : f8E8M0FNU to f32
      %yf = arith.extf %y : f8E4M3FN to f32
      %syf = arith.extf %sy : f8E8M0FNU to f32
      %xs = arith.mulf %xf, %sxf : f32
      %ys = arith.mulf %yf, %syf : f32
      %product = arith.mulf %xs, %ys : f32
      %next = arith.addf %partial, %product : f32
      linalg.yield %next : f32
    }} -> {acc}
    %empty_out = tensor.empty() : {out}
    %result = linalg.generic {{
      indexing_maps = [affine_map<(m, n) -> (m, n)>, affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]
    }} ins(%sum : {acc}) outs(%empty_out : {out}) {{
    ^bb0(%v: f32, %unused: bf16):
      %narrow = arith.truncf %v : f32 to bf16
      linalg.yield %narrow : bf16
    }} -> {out}
    func.return %result : {out}
  }}
}}
'''


def check_shape(arithmetic, m: int, k: int, n: int):
    if arithmetic.k_multiple and k % arithmetic.k_multiple:
        raise ValueError(f"K={k} is not a multiple of configuration.native_projection.k_multiple="
                         f"{arithmetic.k_multiple} (one E8M0 scale block); the native projection refuses it")
    if arithmetic.mn_multiple and (m % arithmetic.mn_multiple or n % arithmetic.mn_multiple):
        raise ValueError(f"M={m}, N={n} are not multiples of configuration.native_projection."
                         f"m_and_n_multiple={arithmetic.mn_multiple}")


def from_codes(design, mapping: str, case: dict, lhs, lhs_scales, rhs, rhs_scales, *,
               source: str = "explicit codes") -> dict:
    """A complete test for explicit codes; raises ValueError (incl. OutsideDomain) on refusal."""
    arithmetic = resolve(design, mapping)
    m, k, n = len(lhs), len(rhs), len(rhs[0])
    check_shape(arithmetic, m, k, n)
    storage = design.tile_storage(mapping)
    if not storage["fits"]:
        raise ValueError("the declared minimum tile allocation exceeds on-chip capacity")
    expected = project(arithmetic, lhs, lhs_scales, rhs, rhs_scales)
    mathematical = mathematical_check(arithmetic, lhs, lhs_scales, rhs, rhs_scales, expected)
    if not mathematical["within_bound"]:
        raise ValueError("declared arithmetic exceeds its derived error bound against the exact product")
    return {
        "schema": "merlin.design_test", "design_sha256": design.sha256, "case": dict(case),
        "inputs": {"lhs": lhs, "lhs_scales": lhs_scales, "rhs": rhs, "rhs_scales": rhs_scales},
        "encodings": {"lhs": "f8E4M3FN bits [M][K]", "lhs_scales": "f8E8M0FNU bits [K/32][M]",
                      "rhs": "f8E4M3FN bits [K][N]", "rhs_scales": "f8E8M0FNU bits [K/32][N]",
                      "expected": "bf16 bits [M][N]"},
        "input_source": source,
        "expected": expected, "program": program(m, k, n, arithmetic.scale_block),
        "numerical_policy": arithmetic.record(),
        "comparison": {"kind": "exact_bf16_bits", "zero": "+0 and -0 compare equal",
                       "declared_by": "nums.policy.kernel_comparison",
                       "program_semantics": "program.mlir states the mathematical block-scaled product with "
                                            "f32 accumulation; device results compare with `expected`."},
        "checks": {"numerical": "declared_block_scaled_bf16", "mathematical_reference": mathematical,
                   "device_execution": "not_checked"},
        "minimum_tile_storage": storage, "source_hashes": dict(design.source_hashes),
    }


def generate_block_scaled(design, case: dict, *, max_elements: int = 1_000_000) -> dict:
    m, k, n = case["m"], case["k"], case["n"]
    if type(max_elements) is not int or max_elements < 1 or m * k + k * n + m * n > max_elements:
        raise ValueError("test exceeds the selected element budget")
    check_shape(resolve(design, case["mapping"]), m, k, n)
    operands = draw_operands(design, case["mapping"], m, k, n, case["seed"])
    return from_codes(design, case["mapping"], case, *operands,
                      source="seeded Gaussian values with per-block magnitudes 2**[-8, 8], scaled by the "
                             "declared E8M0 rule and rounded nearest-even to E4M3 (the golden depends only "
                             "on the codes)")


# ------------------------------------------------------------------ first-example suite

def first_examples(design, mapping: str = "projection") -> list[tuple[str, dict, object]]:
    """(name, case, inputs-or-None) for the basic, tail, boundary and refusal examples."""
    arithmetic = resolve(design, mapping)
    tile, block = arithmetic.mn_multiple or arithmetic.tile_k, arithmetic.scale_block
    bias = arithmetic.scale_bias
    one = 0x38  # E4M3 1.0

    def case(name, m, k, n, seed=0):
        return {"name": name, "mapping": mapping, "m": m, "k": k, "n": n, "input_bound": None, "seed": seed}

    def filled(m, k, n, a, b, sa=bias, sb=bias):
        g = -(-k // block)
        return ([[a] * k for _ in range(m)], [[sa] * m for _ in range(g)],
                [[b] * n for _ in range(k)], [[sb] * n for _ in range(g)])

    m = n = tile
    examples = [("basic", case("basic", m, 2 * block, n, 7), None),
                ("k_tail", case("k_tail", m, block + arithmetic.tile_k, n, 7), None)]
    # Operand boundaries inside the lane range: +-448 against 1/16, the smallest subnormal and
    # normal, negative zero, and a lane-15 product of two subnormals (2**-18, never clamped).
    lhs, ls, rhs, rs = filled(m, 2 * block, n, 0x00, 0x00)
    for i in range(m):
        for kk in range(2 * block):
            lane = kk % arithmetic.tile_k
            lhs[i][kk] = [0x7E, 0xFE, 0x01, 0x08, 0x80, one][(i + lane) % 6] if lane < 15 else 0x01
    for kk in range(2 * block):
        for j in range(n):
            lane = kk % arithmetic.tile_k
            rhs[kk][j] = (0x01 if lane == 15 else [0x18, 0x98, 0x01, 0x08, 0x10][(j + kk) % 5]) if (j + kk) % 3 else 0x00
    examples.append(("e4m3_extremes", case("e4m3_extremes", m, 2 * block, n), (lhs, ls, rhs, rs)))
    # Scale boundaries: codes 0 and 254 that cancel, BF16 subnormal results, and full underflow.
    lhs, ls, rhs, rs = filled(m, 2 * block, n, one, 0x30)  # 1.0 * 0.5
    ls[0], rs[0] = [254] * m, [0] * n  # 2**127 * 2**-127
    for i in range(m // 2, m):
        lhs[i][:block] = [0] * block  # these rows read only the second block
    ls[1] = [0] * m
    rs[1] = [127 - (j % 4) * 4 if j < n // 2 else 0 for j in range(n)]
    examples.append(("e8m0_extremes", case("e8m0_extremes", m, 2 * block, n), (lhs, ls, rhs, rs)))
    nan_operand = filled(m, block, n, one, one)
    nan_operand[0][0][0] = E4M3_NAN
    examples.append(("nan_operand", case("nan_operand", m, block, n), nan_operand))
    nan_scale = filled(m, block, n, one, one)
    nan_scale[1][0][0] = arithmetic.scale_nonfinite
    examples.append(("nan_scale", case("nan_scale", m, block, n), nan_scale))
    examples.append(("lane_overflow", case("lane_overflow", m, block, n), filled(m, block, n, 0x7E, 0x7E)))
    examples.append(("bf16_overflow", case("bf16_overflow", m, block, n), filled(m, block, n, one, one, 254, 254)))
    return examples


def write_examples(design, out, mapping: str = "projection") -> dict:
    import json
    from pathlib import Path

    out = Path(out)
    if out.exists():
        raise FileExistsError("example output must be a fresh directory")
    summary = {}
    for name, case, inputs in first_examples(design, mapping):
        directory = out / name
        directory.mkdir(parents=True)
        try:
            if inputs is None:
                test = generate_block_scaled(design, case)
            else:
                test = from_codes(design, mapping, case, *inputs, source="authored boundary codes")
        except (ValueError, NotImplementedError) as error:
            refusal = {"case": case, "refused": type(error).__name__, "reason": str(error),
                       "domain": isinstance(error, OutsideDomain)}
            if inputs is not None:
                refusal["inputs"] = dict(zip(("lhs", "lhs_scales", "rhs", "rhs_scales"), inputs))
            (directory / "refusal.json").write_text(json.dumps(refusal, indent=1) + "\n", encoding="utf-8")
            summary[name] = f"refused: {error}"
            continue
        (directory / "program.mlir").write_text(test.pop("program"), encoding="utf-8")
        (directory / "test.json").write_text(json.dumps(test, indent=1) + "\n", encoding="utf-8")
        summary[name] = "golden: " + json.dumps(test["checks"]["mathematical_reference"]["screening"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    import argparse
    from merlin.contracts import load_design

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec")
    parser.add_argument("--mapping", default="projection")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    for name, line in write_examples(load_design(args.spec), args.out, args.mapping).items():
        print(f"{name}: {line}")
    return 0


__all__ = ["INTERPRETATION", "draw_operands", "first_examples", "from_codes", "generate_block_scaled",
           "mathematical_check", "program", "write_examples"]

if __name__ == "__main__":
    raise SystemExit(main())
