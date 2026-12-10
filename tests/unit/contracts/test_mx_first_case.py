"""First MX-Gemmini cases: one block-scaled FP8 projection through the generated tile dialect.

The expected values are computed here with NumPy and ml_dtypes on inputs whose every declared
rounding is exact, independently of ``block_scaled_tile_product``. Cases whose result depends on
behavior the spec leaves unresolved are checked as refusals.
"""

from pathlib import Path

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from merlin.compiler.discovery import discover  # noqa: E402
from merlin.compiler.placement import place  # noqa: E402
from merlin.contracts import load_design  # noqa: E402
from merlin.contracts.dialects.tile_runner import run  # noqa: E402
from merlin.contracts.dialects.virtual import (  # noqa: E402
    block_scaled_tile_signatures, virtual_files, virtual_tile_signatures)

DESIGN = Path(__file__).resolve().parents[3] / "examples" / "designs" / "mx_gemmini" / "spec"
M = N = WINDOW = 16
BLOCK = 32


@pytest.fixture(scope="module")
def design():
    return load_design(DESIGN)


@pytest.fixture(scope="module")
def tile(design, tmp_path_factory):
    root = tmp_path_factory.mktemp("mx-tile")
    for name, text in virtual_files(design).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def window(lhs, lhs_scale, rhs, rhs_scale, acc):
        out = run(root, root / "tests/tile/projection.mlir", "projection",
                  _codes(lhs), bytes(lhs_scale), _codes(rhs), bytes(rhs_scale), _bf16(acc))
        return np.frombuffer(out, np.uint16).view(ml_dtypes.bfloat16).reshape(M, N)

    return window


def _codes(values):
    return np.asarray(values, np.float32).astype(ml_dtypes.float8_e4m3fn).view(np.uint8).tobytes()


def _bf16(values):
    return np.asarray(values, np.float32).astype(ml_dtypes.bfloat16).view(np.uint16).tobytes()


def _reference(a, sa, b, sb):
    """Independent value of the declared projection on its exact domain: per-window sums scaled by
    2^(sa+sb-254), rounded to BF16 and accumulated in BF16."""
    acc = np.zeros((a.shape[0], b.shape[1]), ml_dtypes.bfloat16)
    for start in range(0, a.shape[1], WINDOW):
        block = start // BLOCK
        total = a[:, start:start + WINDOW].astype(np.float64) @ b[start:start + WINDOW].astype(np.float64)
        scale = np.exp2(sa[block][:, None].astype(np.float64) + sb[block][None, :] - 254)
        acc = (acc.astype(np.float32) + (total * scale).astype(np.float32).astype(ml_dtypes.bfloat16)
               .astype(np.float32)).astype(ml_dtypes.bfloat16)
    return acc


def _native_legal(design, m, n, k):
    """Shape legality of the native projection, read from the selected configuration."""
    native = design.software["configuration"]["native_projection"]
    tile = native["m_and_n_multiple"]
    return m % tile == 0 and n % tile == 0 and k % native["k_multiple"] == 0


def _project(window, a, sa, b, sb):
    acc = np.zeros((M, N), np.float32)
    for start in range(0, a.shape[1], WINDOW):
        block = start // BLOCK
        acc = window(a[:, start:start + WINDOW], sa[block], b[start:start + WINDOW], sb[block], acc)
    return acc


# WORKING: the projection signature comes from the declared lane model, not the target name.
def test_tile_signature_is_derived_from_the_declared_lane_model(design):
    (signature,) = block_scaled_tile_signatures(design).values()
    policy = design.numerics["policy"]
    assert signature.mnk == (M, N, WINDOW) and signature.fraction_bits == 3
    assert list(map(list, signature.schedule)) == policy["lane_precision_by_mesh"]["16"]
    assert signature.shapes[1] == (BLOCK // BLOCK, M) and signature.scale == "f8E8M0FNU"
    assert virtual_tile_signatures(design) == {}  # the two-operand consumers never see it
    changed = load_design(DESIGN)
    changed.numerics["policy"]["model"]["lane"]["addition"] = "rounded"
    assert block_scaled_tile_signatures(changed) == {}


# WORKING: basic case. K = 32 is one scale block, two mesh windows chained through the BF16 accumulator.
def test_basic_projection_matches_independent_bf16_reference(tile):
    rng = np.random.default_rng(7)
    a = rng.integers(-1, 2, (M, BLOCK)).astype(np.float32)
    b = rng.integers(-2, 3, (BLOCK, N)).astype(np.float32)
    sa = rng.integers(125, 130, (1, M)).astype(np.uint8)
    sb = rng.integers(125, 130, (1, N)).astype(np.uint8)
    actual = _project(tile, a, sa, b, sb)
    expected = _reference(a, sa, b, sb)
    assert np.array_equal(actual.view(np.uint16), expected.view(np.uint16))
    assert np.any(expected != 0)


# WORKING (legality) / SKELETON (device): tails come from the configuration, padding is value-preserving.
def test_tail_shapes_follow_the_native_projection_constraints(design, tile):
    assert _native_legal(design, 16, 16, 32) and _native_legal(design, 32, 48, 64)
    assert not _native_legal(design, 24, 16, 32)  # M tail
    assert not _native_legal(design, 16, 16, 48)  # K tail inside a scale block
    assert not _native_legal(design, 16, 16, 16)  # one window is half a scale block
    # A K = 20 tail zero-padded to one block gives the unpadded value: padded codes add exact zeros.
    rng = np.random.default_rng(3)
    a = np.zeros((M, BLOCK), np.float32)
    b = np.zeros((BLOCK, N), np.float32)
    a[:, :20] = rng.integers(-1, 2, (M, 20))
    b[:20] = rng.integers(-2, 3, (20, N))
    sa, sb = np.full((1, M), 127, np.uint8), np.full((1, N), 128, np.uint8)
    unpadded = (a[:, :20].astype(np.float64) @ b[:20] * 2.0).astype(np.float32).astype(ml_dtypes.bfloat16)
    assert np.array_equal(_project(tile, a, sa, b, sb).view(np.uint16), unpadded.view(np.uint16))


# WORKING: numerical boundary. The declared product truncation is observable in one cell.
def test_truncated_product_is_not_rounded(tile):
    a, b = np.zeros((M, WINDOW), np.float32), np.zeros((WINDOW, N), np.float32)
    a[0, 0], b[0, 0] = 1.625, 1.375  # exact product 2.234375
    unit = np.full((1, 16), 127, np.uint8)
    out = tile(a, unit[0], b, unit[0], np.zeros((M, N), np.float32))
    assert out[0, 0] == 2.0 and float(np.float32(2.234375).astype(ml_dtypes.bfloat16)) == 2.234375
    assert float(np.float32(2.25).astype(ml_dtypes.bfloat16)) != out[0, 0]  # nearest would give 2.25


@pytest.mark.parametrize("case", ["lane_overflow", "lane_rounding_ambiguity", "scale_range", "nan_scale"])
def test_undeclared_behavior_is_refused(tile, case):
    a, b = np.zeros((M, WINDOW), np.float32), np.zeros((WINDOW, N), np.float32)
    sa, sb = np.full(M, 127, np.uint8), np.full(N, 127, np.uint8)
    if case == "lane_overflow":  # 8 * 8 summed four times leaves the E4M4 lanes
        a[0], b[:, 0] = 8.0, 8.0
        match = "overflows"
    elif case == "lane_rounding_ambiguity":  # 7 + 1/8 at the last E4M4 lane, read next by an E4M5 lane
        a[0, :8], b[:8, 0] = [1.0] * 7 + [0.125], 1.0
        match = "exact lane sum is rounded"
    elif case == "scale_range":
        a[0, 0], b[0, 0], sa[0], sb[0] = 1.0, 1.0, 254, 254
        match = "E8M0 range"
    else:
        sa[0] = 255
        match = "nonfinite E8M0"
    with pytest.raises(Exception, match=match):
        tile(a, sa, b, sb, np.zeros((M, N), np.float32))


# WORKING: fusion to accept. Two windows sharing a scale block fuse through the BF16 accumulator
# operand (the native loop's accumulate flag), and the BF16 readout widens exactly to the FP32
# application result declared in sw.py.
def test_window_accumulation_and_fp32_readout_fuse(design, tile):
    rng = np.random.default_rng(11)
    a = rng.integers(-1, 2, (M, BLOCK)).astype(np.float32)
    b = rng.integers(-2, 3, (BLOCK, N)).astype(np.float32)
    s = np.full((1, 16), 127, np.uint8)
    fused = _project(tile, a, s, b, s)
    assert np.array_equal(fused.view(np.uint16), _reference(a, s, b, s).view(np.uint16))
    widened = fused.astype(np.float32)
    assert np.array_equal(widened.astype(ml_dtypes.bfloat16).view(np.uint16), fused.view(np.uint16))
    assert design.software["mappings"]["projection"]["result"]["application"] == {"dtype": "fp32.raw", "bits": 32}


# WORKING as a refusal record / SKELETON for a device region: a window cannot straddle scale blocks,
# and today's discovery admits no floating contraction for MX at all.
def test_cross_block_window_and_float_dispatch_are_refused(design, tile):
    (signature,) = block_scaled_tile_signatures(design).values()
    assert signature.shapes[1][0] == 1  # one scale per row per window: offset 16..48 spans two blocks
    assert design.numerics["policy"]["scale_block"] % signature.mnk[2] == 0
    source = (Path(__file__).with_name("mx_projection_source.mlir")).read_text()
    report = discover(design, source)
    assert report["regions"] == [] and report["refusals"] == []  # silently skipped, see REPORT
    (site,) = place(source, [design], {"units": ["mx_gemmini"]}).sites
    assert site.kind == "float" and site.alternatives == [{"unit": "host", "variant": None}]
    assert site.why == "no unit has a legal region for it"
