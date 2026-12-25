"""NVDLA INT8 convolution formats and the conversion of its sums back to INT8."""

from merlin.contracts import signed

FORMATS = {
    "operand": signed(8),
    "partial_sum": signed(19),   # eight products, summed in one multiplier row
    "accumulator": signed(34),   # saturates; CACC hands SDP a saturated 32-bit value
    "result": signed(8),
}

# result = saturate_int8(round((sum - offset) * scale / 2**shift)), with halves rounded away from zero
OUTPUT_CONVERSION = {
    "input": "int32", "offset_bits": 32, "scale_bits": 16, "shift_bits": 6,
    "rounding": "half_away_from_zero", "overflow": "saturate",
    "scope": "One offset, scale and shift for the whole layer.",
}


def numerics():
    return {
        "schema": "merlin.design.nums", "target": "nvdla",
        "formats": FORMATS, "functions": {}, "reductions": {},
        "policy": {"output_conversion": OUTPUT_CONVERSION},
        "unresolved": ["No reduction is declared yet, so Merlin generates no numerical tests for this design. "
                       "sims/check_isa.py compares both simulators with its own integer convolution."],
    }
