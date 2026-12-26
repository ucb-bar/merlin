"""The INT8 arithmetic of nv_small: exact sums, one scale at the end, and halves rounded away from zero."""

from merlin.contracts import signed
from merlin.contracts.numerics.data_format import DataFormat, FloatType

SCALE = FloatType(6, 14, bias=49, signed=False, specials="finite", zero=False)
RATIO = FloatType(5, 14, bias=10, signed=True, specials="finite")
FORMATS = {
    "int8": signed(8), "int16": signed(16), "int32": signed(32),
    "scale": DataFormat("scale", SCALE).record(), "ratio": DataFormat("ratio", RATIO).record(),
}


def numerics():
    return {
        "schema": "merlin.design.nums", "target": "nvdla",
        "formats": FORMATS, "functions": {}, "reductions": {},
        "conversions": {"int8": {"ties": "away", "tolerance": "rounding"}},
        "tolerances": {"average": {"relative": 0.0, "absolute": 1.0}, "rounding": {"relative": 0.0, "absolute": 1.0}},
        "policy": {
            "sums": "CACC sums in 34 bits and saturates to int32. SDP adds, multiplies and compares in int32, which it saturates to. A bias of "
                    "int32 is added in two halves of 16 bits, which is exact if the whole sum fits into int32.",
            "scale": "An unsigned number with 6 exponent bits and 14 fraction bits: a 15-bit factor / 2**shift, with a shift from 0 to 63. "
                     "The factor of the hardware also has a sign, and it can be smaller, which adds no number that is needed.",
            "ratio": "A signed number with 5 exponent bits and 14 fraction bits: factor / 2**k, with a factor of 15 bits and k from 0 to 23. "
                     "It says how much larger the scale of one tensor is than that of another one that is added to it.",
            "output_conversion": "int8(round(sum * scale)), computed without any rounding before the last one. Halves are rounded away "
                                 "from zero, and larger numbers saturate.",
            "rounding": "A program may round halves to the even integer and scale by any FP32 number, as PyTorch does. Its result can then "
                        "be 1 away from this one: a half goes the other way, or the scale has 15 bits instead of 24. That is accepted.",
        },
        "unresolved": ["The output conversion can subtract an int32 offset first (cvt_offset). Every operation keeps it at 0."],
    }
