"""Check the selected MX tile ABI and bounded arithmetic."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tests.assertions import raises

from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import (
    evaluate_virtual_tile, mx_fp8_tile_signature, sample_virtual_tile, virtual_tile_signatures, with_tile_reduction,
)
from merlin.contracts.numerics import mx_block
from merlin.contracts.numerics.data_format import DataFormat


DESIGN = Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini/spec"


@pytest.fixture
def selected():
    design = load_design(DESIGN)
    return design, next(iter(design.software["mappings"]))


def test_both_mesh_windows_feed_a_scaled_bf16_result(selected):
    design, mapping = selected
    signature = mx_fp8_tile_signature(design, mapping)
    assert signature.shapes == ((16, 33), (33, 16), (16, 16))
    left = bytearray(16 * 33)
    right = bytearray(33 * 16)
    left[32::33] = bytes([127]) * 16
    right[-16:] = bytes([127]) * 16
    left[3 * 33 + 32] = 128  # multiply row 3 by 2
    right[-16 + 5] = 126  # divide column 5 by 2
    left[3 * 33], right[5] = 0x38, 0xc0  # +1 * -2, first window
    left[3 * 33 + 17], right[17 * 16 + 5] = 0x40, 0x48  # +2 * +4, second window
    left[15], right[15 * 16] = 0x01, 0x81  # negative product below 2^-16 flushes
    expected = bytearray(16 * 16 * 2)
    cell = (3 * 16 + 5) * 2
    expected[cell:cell + 2] = bytes.fromhex("c040")  # BF16 +6
    assert evaluate_virtual_tile(design, mapping, bytes(left), bytes(right)) == bytes(expected)


def test_each_lane_rounds_its_sum_before_the_next_lane_reads_it(selected):
    design, mapping = selected
    assert design.numerics["policy"]["reduction"].endswith("round the sum to lane precision (nearest even)")
    left = bytearray(16 * 33)
    right = bytearray(33 * 16)
    left[32::33] = right[-16:] = bytes([127]) * 16
    # Lane 7 is the last (4, 4) lane and lane 8 is (4, 5): a sum needing a fifth fraction bit
    # rounds at lane 7. Added exactly, it would survive lane 8 and reach BF16.
    right[0], right[7 * 16] = 0x38, 0x38  # column 0 is +1 at lanes 0 and 7
    left[0], left[7] = 0x38, 0x10  # row 0: 1 + 2^-5 ties to even, down to 1
    left[33], left[33 + 7] = 0x38, 0x1c  # row 1: 1 + 3 * 2^-5 ties to even, up to 1.125
    expected = bytearray(16 * 16 * 2)
    expected[0:2] = bytes.fromhex("803f")  # BF16 1.0, not 1.03125
    expected[32:34] = bytes.fromhex("903f")  # BF16 1.125, not 1.09375
    assert evaluate_virtual_tile(design, mapping, bytes(left), bytes(right)) == bytes(expected)


def test_a_whole_block_tile_is_four_window_tiles(selected):
    design, window = selected
    lhs, rhs = sample_virtual_tile(design, "matmul_fp8", np.random.default_rng(5))
    assert (lhs.shape, rhs.shape) == ((32, 33), (33, 32))
    whole = np.frombuffer(evaluate_virtual_tile(design, "matmul_fp8", lhs.tobytes(), rhs.tobytes()), "<u2")
    parts = [[np.frombuffer(evaluate_virtual_tile(design, window, lhs[i:i + 16].tobytes(), rhs[:, j:j + 16].tobytes()),
                            "<u2").reshape(16, 16) for j in (0, 16)] for i in (0, 16)]
    assert whole.any() and np.array_equal(whole.reshape(32, 32), np.block(parts))


def test_refuses_forged_scale_and_nonfinite_operands(selected):
    design, mapping = selected
    a = bytearray(16 * 33)
    w = bytearray(33 * 16)
    a[32::33] = w[-16:] = bytes([127]) * 16
    a[0] = 0x7f
    with raises(ValueError, contains="nonfinite E4M3FN"):
        evaluate_virtual_tile(design, mapping, bytes(a), bytes(w))
    a[0], w[-1] = 0, 255
    with raises(ValueError, contains="nonfinite E8M0"):
        evaluate_virtual_tile(design, mapping, bytes(a), bytes(w))
    a[32], w[-1] = 0, 0
    with raises(ValueError, contains="combined E8M0 scale"):
        evaluate_virtual_tile(design, mapping, bytes(a), bytes(w))


def test_changed_scale_abi_disables_this_evaluator(selected):
    original, mapping = selected
    changed = deepcopy(original)
    changed.numerics["policy"]["operand_scale"]["bias"] = 126
    assert mx_fp8_tile_signature(changed, mapping) is None


def test_the_product_rule_in_nums_is_the_one_the_evaluator_uses():
    numerics = load_design(DESIGN).numerics
    rule, kind = numerics["products"]["mesh"], DataFormat.from_record("mxfp8", numerics["formats"]["mxfp8"]).element
    values = np.array([value for code in range(256) if np.isfinite(value := kind.decode(code)) and value > 0])
    exact = np.outer(values, values)
    fraction, exponent = np.frexp(exact)
    kept = np.ldexp(np.floor(np.ldexp(fraction, rule["fraction_bits"] + 1)), exponent - rule["fraction_bits"] - 1)
    expected = np.where(kept < rule["flush_below"], 0, np.minimum(kept, rule["limit"]))
    pairs = [(numerator, 1 - denominator.bit_length()) for numerator, denominator in map(float.as_integer_ratio, values)]
    products = [[mx_block._mx_product(a, b) for b in pairs] for a in pairs]
    assert np.array_equal([[m * 2.0**e for m, e in row] for row in products], expected)


@pytest.mark.parametrize(("second", "expected"), [
    (24, "80436043"),  # +8: 28 x 10 = 280 truncates to 256; 28 x 8 = 224
    (31, "8043e043"),  # +28: 280 truncates to 256; 28 x 28 = 784 saturates to 448
])
def test_fp6_lut_products_saturate_at_448(selected, second, expected):
    design, _ = selected
    mapping = "matmul_fp6_lut"
    assert virtual_tile_signatures(design)[mapping].shapes == ((1, 736), (1, 736), (32, 32))
    a, b = bytearray(736), bytearray(736)
    a[512:544] = b[512:544] = bytes([127]) * 32
    a[15] = 1  # Use the final lane of the first reduction window.
    b[15 * 16] = 0x21
    a[544:556] = (31 << 6).to_bytes(12, "little")  # +28
    b[544:556] = ((25 << 6) | (second << 12)).to_bytes(12, "little")  # +10, then `second`
    assert evaluate_virtual_tile(design, mapping, bytes(a), bytes(b)) == bytes.fromhex(expected) + bytes(2044)


@pytest.mark.parametrize(("mapping", "codebook"), [("matmul_fp4", False), ("matmul_fp6_lut", True)])
def test_multiblock_packed_tile_uses_separate_row_and_column_scales(selected, mapping, codebook):
    design, _ = selected
    expanded, names = with_tile_reduction(design, [mapping], 64)
    selected_mapping = names[mapping]
    assert design.software["mappings"][mapping]["tile"] == [32, 32, 32]
    signature = virtual_tile_signatures(expanded)[selected_mapping]
    width = 1088 + (192 if codebook else 0)
    assert signature.shapes == ((1, width), (1, width), (32, 32))
    a, b = bytearray(width), bytearray(width)
    a[1024:1088] = b[1024:1088] = bytes([127]) * 64
    if codebook:
        a[1100:1112] = (12 << 6).to_bytes(12, "little")  # E3M2 +1 for row pair 1
        b[1112:1124] = (48 << 6).to_bytes(12, "little")  # E3M2 -2 for column pair 2
    ca, cb = (1, 1) if codebook else (2, 12)
    for k in (0, 16, 32, 48):
        a[64 + k], b[16 * k + 2] = ca, cb  # [2,4] contributes +1 × -2 per mesh window
    a[1024 + 32 + 2] = 129
    b[1024 + 32 + 4] = 126
    expected = bytearray(2048)
    offset = 2 * (32 * 2 + 4)
    expected[offset:offset + 2] = bytes.fromhex("40c1")  # -4 -8 = -12
    assert evaluate_virtual_tile(expanded, selected_mapping, bytes(a), bytes(b)) == bytes(expected)
    with raises(ValueError, contains="does not fit"):
        with_tile_reduction(design, [mapping], 8192)


@pytest.mark.parametrize("mapping", ["projection", "matmul_fp8", "matmul_fp8_unscaled", "matmul_fp4", "matmul_fp6_lut"])
def test_sampled_tile_operands_are_inside_the_reference_domain(mapping):
    design = load_design(DESIGN)
    shapes = virtual_tile_signatures(design)[mapping].shapes
    for seed in range(8):
        lhs, rhs = sample_virtual_tile(design, mapping, np.random.default_rng(seed))
        assert (lhs.shape, rhs.shape) == shapes[:2]
        # The bounded reference raises outside its domain; a result of zeros would exercise none of it.
        assert any(evaluate_virtual_tile(design, mapping, lhs.tobytes(), rhs.tobytes()))


def test_square_packed_activation_keeps_pair_major_layout(selected):
    import numpy as np

    from merlin.contracts.numerics.mx_block import mx_packed_block_operands

    design, _ = selected
    signature = virtual_tile_signatures(design)["matmul_fp6_lut"]
    m, n, k = signature.mnk
    lhs, _ = mx_packed_block_operands(np.random.default_rng(42), m, n, signature.lane_precision,
                                     signature.packed_format, k, 127)
    pair_major = np.random.default_rng(42).integers(0, 256, size=(m // 2, k), dtype=np.uint8)
    np.testing.assert_array_equal(lhs[:pair_major.size], pair_major.ravel())
