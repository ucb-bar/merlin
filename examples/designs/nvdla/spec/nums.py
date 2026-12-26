"""The INT8 arithmetic of nv_small: exact sums, one scale at the end, and halves rounded away from zero."""

from merlin.contracts import signed
from merlin.contracts.numerics.data_format import DataFormat, FloatType

SCALE = FloatType(6, 14, bias=49, signed=False, specials="finite", zero=False)
FORMATS = {
    "int8": signed(8), "int16": signed(16), "int32": signed(32),
    "scale": DataFormat("scale", SCALE).record(),
}


def numerics():
    return {
        "schema": "merlin.design.nums", "target": "nvdla",
        "formats": FORMATS, "functions": {}, "reductions": {},
        "conversions": {"int8": {"ties": "away", "tolerance": "rounding"}},
        "tolerances": {"average": {"relative": 0.0, "absolute": 1.0}, "rounding": {"relative": 0.0, "absolute": 1.0}},
        "policy": {
            "sums": "CACC sums in 34 bits and saturates to int32. SDP adds, multiplies and compares in int32, which it saturates to.",
            "scale": "An unsigned number with 6 exponent bits and 14 fraction bits: a 15-bit factor / 2**shift, with a shift from 0 to 63. "
                     "The factor of the hardware also has a sign, and it can be smaller, which adds no number that is needed.",
            "output_conversion": "int8(round(sum * scale)), computed without any rounding before the last one. Halves are rounded away "
                                 "from zero, and larger numbers saturate.",
            "rounding": "A program may round halves to the even integer and scale by any FP32 number, as PyTorch does. Its result can then "
                        "be 1 away from this one: a half goes the other way, or the scale has 15 bits instead of 24. That is accepted.",
        },
        "unresolved": ["The output conversion can subtract an int32 offset first (cvt_offset). Every operation keeps it at 0.",
                       "A bias has 16 bits. One of 32 bits is the sum of two operands, one in each SDP stage, of which "
                       "bn_alu_shift_value shifts the second one left."],
    }
