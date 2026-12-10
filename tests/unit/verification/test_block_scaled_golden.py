"""MX block-scaled goldens checked by an evaluator that shares no code with the generator.

The generator's evaluator (``merlin.verification.block_scaled``) works on integer significands.
``independent`` below reads the same declared policy fields and recomputes the projection in
float64 with numpy and ml_dtypes: codes decode through ml_dtypes, every product and lane sum is
exact in binary64, lane rounding uses ``np.rint`` at the lane's grid, and BF16 rounding is the
ml_dtypes binary64-to-bfloat16 cast. Agreement is exact BF16 bits (nums.policy.kernel_comparison);
the design leaves the sign of zero unresolved, so +0 and -0 compare equal.
"""

import json
from pathlib import Path

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from merlin.contracts import load_design  # noqa: E402
from merlin.testgen import generate_matmul  # noqa: E402
from merlin.testgen.matmul.block_scaled import first_examples, from_codes, write_examples  # noqa: E402
from merlin.verification.block_scaled import OutsideDomain  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
MX = ROOT / "examples/designs/mx_gemmini/spec"


class Overflow(Exception):
    pass


def _lane_round(x, exponent_bits, fraction_bits):
    """Nearest-even rounding of binary64 values to an IEEE-style (e, m) grid with subnormals."""
    bias = 2 ** (exponent_bits - 1) - 1
    _, exponent = np.frexp(x)
    grid = np.maximum(exponent - 1, 1 - bias) - fraction_bits
    out = np.where(x == 0, 0.0, np.ldexp(np.rint(np.ldexp(x, -grid)), grid))
    if np.any(np.abs(out) >= 2.0 ** (bias + 1)):
        raise Overflow
    return out


def independent(design, inputs, *, round_sum_in_lane=True):
    policy = design.numerics["policy"]
    lanes = policy["lane_precision_by_mesh"][str(design.software["configuration"]["mesh_dim"])]
    tile_k = design.software["mappings"]["projection"]["tile"][2]
    block, bias = policy["scale_block"], policy["operand_scale"]["bias"]
    assert policy["product"] == "truncate to three fraction bits without exponent clamping"
    a = np.asarray(inputs["lhs"], np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    b = np.asarray(inputs["rhs"], np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    sa = np.asarray(inputs["lhs_scales"], np.uint8).view(ml_dtypes.float8_e8m0fnu).astype(np.float64)
    sb = np.asarray(inputs["rhs_scales"], np.uint8).view(ml_dtypes.float8_e8m0fnu).astype(np.float64)
    if np.isnan(a).any() or np.isnan(b).any() or np.isnan(sa).any() or np.isnan(sb).any():
        raise Overflow
    m, k = a.shape
    total = np.zeros((m, b.shape[1]))
    for start in range(0, k, tile_k):
        s = np.zeros_like(total)
        for lane in range(min(tile_k, k - start)):
            p = np.outer(a[:, start + lane], b[start + lane, :])
            mantissa, exponent = np.frexp(p)  # |mantissa| in [0.5, 1): keep 1 + 3 fraction bits
            p = np.ldexp(np.trunc(np.ldexp(mantissa, 4)), exponent - 4)
            e, f = lanes[lane]
            p = _lane_round(p, e, f)
            s = _lane_round(s, e, f) + p
            if round_sum_in_lane:
                s = _lane_round(s, e, f)
        g = start // block
        # The scale product can leave binary64's exponent range only beyond BF16's, so split it.
        scaled = (s * sa[g][:, None]) * sb[g][None, :]
        y = scaled.astype(ml_dtypes.bfloat16).astype(np.float64)
        total = (total + y).astype(ml_dtypes.bfloat16).astype(np.float64)
        if np.isinf(y).any() or np.isinf(total).any():
            raise Overflow
    return total


def bf16_of(bits):
    return np.asarray(bits, np.uint16).view(ml_dtypes.bfloat16).astype(np.float64)


@pytest.fixture(scope="module")
def design():
    return load_design(MX)


@pytest.fixture(scope="module")
def query(design):
    return generate_matmul(design, "query_projection")


def test_query_projection_matches_independent_golden_bit_for_bit(design, query):
    golden = bf16_of(query["expected"])
    assert golden.shape == (64, 512)
    reference = independent(design, query["inputs"])
    np.testing.assert_array_equal(golden, reference)  # values: +0 == -0, every other bit pattern exact
    assert not np.isnan(golden).any()
    check = query["checks"]["mathematical_reference"]
    assert check["within_bound"] and query["checks"]["device_execution"] == "not_checked"
    assert query["comparison"]["kind"] == "exact_bf16_bits"


def test_lane_sum_rounding_choice_is_observable(design, query):
    # nums.py says "round both inputs ..., then add exactly" without saying where the sum is
    # rounded. Rounding it only at the next lane's input changes the golden bits.
    later = independent(design, query["inputs"], round_sum_in_lane=False)
    assert np.count_nonzero(later != bf16_of(query["expected"])) > 0


def test_program_states_the_mathematical_product(design):
    from merlin.compiler.frontend.ir import parse
    from merlin.verification import reference

    test = from_codes(design, "projection", {"name": "small"}, *_small(design))
    parse(test["program"]).verify()
    inputs = [np.asarray(test["inputs"][name], np.uint8).view(dtype) for name, dtype in (
        ("lhs", ml_dtypes.float8_e4m3fn), ("lhs_scales", ml_dtypes.float8_e8m0fnu),
        ("rhs", ml_dtypes.float8_e4m3fn), ("rhs_scales", ml_dtypes.float8_e8m0fnu))]
    result, = reference.evaluate(reference.parse(test["program"]), inputs)
    a, sa, b, sb = (x.astype(np.float64) for x in inputs)
    exact = (a * np.repeat(sa.T, 32, axis=1)) @ (b * np.repeat(sb, 32, axis=0))
    magnitude = np.abs(a * np.repeat(sa.T, 32, axis=1)) @ np.abs(b * np.repeat(sb, 32, axis=0))
    # f32 accumulation of K terms, then one BF16 rounding.
    k = a.shape[1]
    assert np.all(np.abs(result.astype(np.float64) - exact) <= 2.0 ** -8 * np.abs(exact)
                  + (k + 2) * 2.0 ** -24 * magnitude * 1.01)


def _small(design):
    from merlin.testgen.matmul.block_scaled import draw_operands

    return draw_operands(design, "projection", 16, 64, 16, 3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_small_cases_agree(design, seed):
    from merlin.testgen.matmul.block_scaled import draw_operands

    operands = draw_operands(design, "projection", 16, 96, 32, seed)
    test = from_codes(design, "projection", {"name": f"seed{seed}"}, *operands)
    np.testing.assert_array_equal(bf16_of(test["expected"]), independent(design, test["inputs"]))


def test_first_examples_goldens_and_refusals(design):
    outcomes = {}
    for name, case, inputs in first_examples(design):
        try:
            if inputs is None:
                from merlin.testgen.matmul.block_scaled import generate_block_scaled
                test = generate_block_scaled(design, case)
            else:
                test = from_codes(design, "projection", case, *inputs)
        except OutsideDomain as error:
            outcomes[name] = "domain"
            with pytest.raises(Overflow):
                independent(design, {"lhs": inputs[0], "lhs_scales": inputs[1],
                                     "rhs": inputs[2], "rhs_scales": inputs[3]})
            continue
        except ValueError as error:
            outcomes[name] = "shape"
            assert "k_multiple=32" in str(error)
            continue
        outcomes[name] = "golden"
        np.testing.assert_array_equal(bf16_of(test["expected"]), independent(design, test["inputs"]))
    assert outcomes == {"basic": "golden", "k_tail": "shape", "e4m3_extremes": "golden",
                        "e8m0_extremes": "golden", "nan_operand": "domain", "nan_scale": "domain",
                        "lane_overflow": "domain", "bf16_overflow": "domain"}


def test_scale_extremes_reach_bf16_subnormals_and_cancel_exactly(design):
    name, case, inputs = next(e for e in first_examples(design) if e[0] == "e8m0_extremes")
    out = bf16_of(from_codes(design, "projection", case, *inputs)["expected"])
    # Rows reading both blocks: 2**127 * 2**-127 * 16 products of 0.5, plus negligible tails.
    assert np.all(out[:8] == 16.0)
    # Rows reading only the second block: 8 * 2**(-127 - 4c) and full underflow.
    expected = [2.0 ** -124, 2.0 ** -128, 2.0 ** -132, 0.0]
    for j in range(16):
        assert np.all(out[8:, j] == (expected[j % 4] * 2 if j < 8 else 0.0))


def test_k_tail_is_refused_by_the_declared_native_projection(design):
    with pytest.raises(ValueError, match="k_multiple=32"):
        from_codes(design, "projection", {"name": "tail"}, [[0x38] * 48] * 16, [[127] * 16] * 2,
                   [[0x38] * 16] * 48, [[127] * 16] * 2)


def test_cli_and_example_writer(tmp_path, capsys):
    from merlin.contracts.cli import main

    output = tmp_path / "suite"
    summary = write_examples(load_design(MX), output)
    assert summary["k_tail"].startswith("refused") and summary["basic"].startswith("golden")
    refusal = json.loads((output / "nan_scale" / "refusal.json").read_text())
    assert refusal["domain"] and "255" in refusal["reason"]
    assert (output / "e4m3_extremes" / "program.mlir").is_file()
    assert main(["generate", str(MX), "--case", "query_projection", "--out", str(tmp_path / "cli")]) == 0
    written = json.loads((tmp_path / "cli" / "test.json").read_text())
    assert written["checks"]["numerical"] == "declared_block_scaled_bf16"
    assert "f8E8M0FNU" in (tmp_path / "cli" / "program.mlir").read_text()
