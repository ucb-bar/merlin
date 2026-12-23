"""The generic number format, checked against ml_dtypes for every code of every small type."""

import math

import ml_dtypes
import numpy as np
import pytest

from merlin.contracts.numerics.data_format import (BF16, E2M1, E2M3, E3M2, E4M3, E5M2, E8M0, F16, F32, INT4, INT8,
                                                   BlockScale, Codebook, DataFormat, FloatType, IntegerType,
                                                   microscaling)

TYPES = {
    "f4E2M1FN": (E2M1, ml_dtypes.float4_e2m1fn), "f6E2M3FN": (E2M3, ml_dtypes.float6_e2m3fn),
    "f6E3M2FN": (E3M2, ml_dtypes.float6_e3m2fn), "f8E4M3FN": (E4M3, ml_dtypes.float8_e4m3fn),
    "f8E5M2": (E5M2, ml_dtypes.float8_e5m2), "f8E8M0FNU": (E8M0, ml_dtypes.float8_e8m0fnu),
    "f8E3M4": (FloatType(3, 4), ml_dtypes.float8_e3m4), "f8E4M3": (FloatType(4, 3), ml_dtypes.float8_e4m3),
    "f8E4M3FNUZ": (FloatType(4, 3, specials="negative_zero_nan"), ml_dtypes.float8_e4m3fnuz),
    "f8E5M2FNUZ": (FloatType(5, 2, specials="negative_zero_nan"), ml_dtypes.float8_e5m2fnuz),
    "f8E4M3B11FNUZ": (FloatType(4, 3, bias=11, specials="negative_zero_nan"), ml_dtypes.float8_e4m3b11fnuz),
    "bf16": (BF16, ml_dtypes.bfloat16), "f16": (F16, np.float16),
}


@pytest.mark.parametrize("name", TYPES)
def test_every_code_matches_the_library_type(name):
    ours, library = TYPES[name]
    storage = np.uint16 if ours.bits == 16 else np.uint8
    codes = np.arange(1 << ours.bits, dtype=storage)
    values = codes.view(library).astype(np.float64)
    assert ours.mlir == name
    np.testing.assert_array_equal([ours.decode(int(code)) for code in codes], values)
    finite = [(int(code), value) for code, value in zip(codes, values) if math.isfinite(value)]
    assert all(ours.encode(value) == code for code, value in finite)
    assert ours.max == max(value for _, value in finite)


@pytest.mark.parametrize("name", TYPES)
def test_rounding_matches_the_library_type(name):
    ours, library = TYPES[name]
    rng = np.random.default_rng(0)
    low = math.log2(ours.min_positive) - 2
    values = 2.0 ** rng.uniform(low, math.log2(ours.max), 4000)
    values = np.concatenate([values, np.array([ours.decode(c) for c in range(8)]) * 1.5])
    values = values[(values <= ours.max) & (values > 0)]
    if ours.signed:
        values = np.concatenate([values, -values])
    values = values.astype(np.float32).astype(np.float64)
    if name == "f8E8M0FNU":  # a scale type has no subnormals: smaller values take the smallest code
        values = values[values >= ours.min_positive]
    expected = values.astype(np.float32).astype(library)
    np.testing.assert_array_equal([ours.decode(ours.encode(float(v))) for v in values], expected.astype(np.float64))


def test_wide_types_and_integers():
    for value in (1.0, -0.1, 3.4e38, 1e-45, 2.0**-126):
        assert F32.encode(value) == int(np.float32(value).view(np.uint32))
    assert [F32.mlir, INT8.mlir] == ["f32", "i8"]
    assert [INT4.decode(INT4.encode(v)) for v in (-9, -8, 2.5, 7, 100)] == [-8, -8, 2, 7, 7]
    assert E4M3.encode(1e9) == 0x7E and math.isnan(E4M3.decode(E4M3.encode(1e9, saturate=False)))
    with pytest.raises(ValueError, match="no zero"):
        E8M0.encode(0.0)


def test_one_record_states_every_kind_of_block_scale():
    axes, shape = ("m", "k"), (4, 64)
    formats = {
        "mxfp8": microscaling("mxfp8", E4M3, axis="k"),
        "per_tensor": DataFormat("int8", INT8, (BlockScale(F32, {"m": None, "k": None}),)),
        "per_channel": DataFormat("int8", INT8, (BlockScale(F32, {"k": None}),)),
        "tile": DataFormat("tile", E2M1, (BlockScale(E8M0, {"m": 2, "k": 16}),)),
        # Two levels: a fine integer scale inside a coarse floating one.
        "two_level": DataFormat("two", INT4, (BlockScale(IntegerType(6, False), {-1: 32}),
                                              BlockScale(F32, {-1: 64}, zero_point=INT8))),
        "codebook": microscaling("mxfp6_lut", E3M2, axis="k", codebook=Codebook(4, {"m": 2, "k": None})),
    }
    planes = {name: {key: extent for key, (_, extent) in fmt.planes(axes, shape).items()}
              for name, fmt in formats.items()}
    assert planes["mxfp8"] == {"elements": shape, "scale0": (4, 2)}
    assert planes["per_tensor"]["scale0"] == (1, 1)
    assert planes["per_channel"]["scale0"] == (4, 1)
    assert planes["tile"]["scale0"] == (2, 4)
    assert planes["two_level"] == {"elements": shape, "scale0": (4, 2), "scale1": (4, 1), "zero_point1": (4, 1)}
    assert planes["codebook"]["codebook"] == (2, 1, 16)
    assert [formats[name].bits for name in ("mxfp8", "tile", "codebook")] == [8, 4, 4]
    assert all(DataFormat.from_record(fmt.name, fmt.record()) == fmt for fmt in formats.values())


def test_a_value_is_the_element_times_its_scales():
    fp8 = microscaling("mxfp8", E4M3, axis="k")
    assert fp8.value(E4M3.encode(-1.5), E8M0.encode(2.0**-3)) == -1.5 / 8
    affine = DataFormat("uint8", IntegerType(8, False), (BlockScale(F32, {0: None}, zero_point=INT32_ZERO),))
    assert affine.value(130, (F32.encode(0.5), 128)) == 1.0
    lut = microscaling("lut", E3M2, axis="k", codebook=Codebook(1, {"k": None}))
    assert lut.value(1, E8M0.encode(4.0), table=[E3M2.encode(0.25), E3M2.encode(7.0)]) == 28.0


INT32_ZERO = IntegerType(32)


@pytest.mark.parametrize("build", (
    lambda: FloatType(0, 3), lambda: FloatType(4, 0), lambda: FloatType(4, 3, specials="none"),
    lambda: IntegerType(0), lambda: BlockScale(E8M0, {}), lambda: BlockScale(E8M0, {"k": 0}),
    lambda: DataFormat("", E4M3), lambda: microscaling("x", E4M3, axis="z").planes(("m", "k"), (2, 32)),
))
def test_malformed_formats_are_refused(build):
    with pytest.raises(ValueError):
        build()
