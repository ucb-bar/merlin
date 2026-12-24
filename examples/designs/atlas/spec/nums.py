"""Atlas lane equations for FP8 conversion and BF16 matrix accumulation."""

from base64 import b64encode
from dataclasses import dataclass
from pathlib import Path

from merlin.contracts import floating, scalar, signed

OPERAND, ACCUMULATOR = floating("fp8.e4m3.raw", 8), floating("bf16.raw", 16)
EXPONENT = signed(32)

# MXU0 admits normal operand exponents 1–15 and signed zeros, flushing subnormals. Field 15 reaches
# ±448, and the E4M3FN NaN codes 0x7F and 0xFF stay outside. The multiplier decodes every nonzero
# field alike (sp26-fp-units 9a0cc09 E4M3Mul.scala, under atlas-npu 0079c054), so 0x7F would multiply as 480.
MXU0_RAW_OPERAND_EXPONENT_RANGE = (1, 15)
MXU0_FLUSH_SUBNORMAL_OPERANDS = True
MXU0_PRESERVE_SIGNED_ZERO = True

# VFP8PACK packs a BF16 value exactly when its exponent minus the scale lies in [-6, 7]
# and the four fraction bits E4M3 cannot hold are zero.
PACK_EXPONENT_RANGE = (-6, 7)
PACK_DROPPED_FRACTION_BITS = 4
E8M0_MAX_FINITE = 254
# A pack scale of 2^e saturates in this range, which an E8M0 byte holds as e + 127.
SCALE_EXPONENT_RANGE = (-127, 127)
# The exponent of the largest E4M3 binade. A pack that is scaled at run time takes its peak exponent less this.
SCALED_PACK_HEADROOM = 8
ABSENT = -1 << 31  # the exponent of a tile with no finite nonzero lane


@dataclass(frozen=True)
class AtlasMath:
    """Instruction arithmetic for one tile."""
    tile: int

    @staticmethod
    def relu_bf16(x):
        return 0 if x & 0x8000 else x

    @staticmethod
    def exact_pack(value, scale):
        """BF16 values that pack exactly into the compiler's normal E4M3 range."""
        exponent = (value >> 7) & 255
        packed_exponent = exponent - scale
        low, high = PACK_EXPONENT_RANGE
        normal = 0 < exponent < 255 and low <= packed_exponent <= high
        dropped = (1 << PACK_DROPPED_FRACTION_BITS) - 1
        return scale <= E8M0_MAX_FINITE and (value == 0 or (normal and (value & dropped) == 0))

    @staticmethod
    def readout_fp32(value):
        """BF16 bits widen to FP32 bits 31:16."""
        return value << 16

    @property
    def mxu1(self):
        """MXU1 model 47, npu-model b97b2f5 rtl_math.ipt_row.

        A normalized product is sign * sig * 2^(e-7), 128 <= sig < 256. For a nonempty
        instruction let H = 7 + max(e_products, e_nonzero_seed). Each signed magnitude
        contributes floor(sig * 2^(24 + e - H)) to the wrapping i32 sum, including the BF16
        seed. Normalize the sum to BF16 using RNE, then feed that rounded partial to the next
        K32. The empty sum produces positive zero. The scale exponents apply only once to the
        last readout. The OOT binds the supported domains.
        """
        return {
            "model": {"engine": "anchored_integer_dot", "version": 47},
            "operand_dtype": "fp8_e4m3", "accumulator_dtype": "bf16", "readout_dtype": "bf16",
            "encoding": {"admitted_codes": [[0, 0], [8, 126], [136, 254]], "finite_max": 448,
                         "rounding": "rne", "underflow": "flush_after_rounding", "zero": "positive"},
            "scale": {"kind": "power_of_two", "exponent": list(SCALE_EXPONENT_RANGE), "sum": [-133, 127],
                      "constant_over": "reduction", "restore": "after_last_readout",
                      "restored_domain": "finite_normal_or_zero", "bias": "after_output_cast"},
            "reduction_order": "index_sequential", "reduction_cadence": "per_instruction",
            "accumulation": {"instruction_k": self.tile, "alignment": "truncating", "overflow": "wrap_i32",
                             "normalization": "short_sum", "continuation": "seed_previous_bf16",
                             "readout": "bf16_rne", "tail": "positive_zero"},
        }

    @property
    def policy(self):
        """Round the running sum at every MXU0 PE."""
        low, high = PACK_EXPONENT_RANGE
        return {
            "model": {"engine": "finite_binary_reference"},
            "operand_dtype": "fp8_e4m3", "accumulator_dtype": "bf16", "readout_dtype": "bf16",
            "subnormal_operand_flush": MXU0_FLUSH_SUBNORMAL_OPERANDS,
            "internal_arithmetic": {
                "operand_domain": {"exponent_range": list(MXU0_RAW_OPERAND_EXPONENT_RANGE),
                                   "signed_zero": MXU0_PRESERVE_SIGNED_ZERO},
                "addend_domain": "finite_normal_or_zero", "output_overflow": "finite_bf16_clamp",
            },
            "product_rounding": "accumulator_format", "rounding": "rne",
            "reduction_order": "index_sequential", "reduction_cadence": "per_step",
            "conversion_contract": {
                "bf16_readout": {"result": "fp32.raw", "rule": "preserve BF16 bits in FP32 bits 31:16"},
                "bf16_pack_exact": {
                    "allow_positive_zero": True, "bf16_exponent": [1, 254],
                    "bf16_fraction_low_zero_bits": PACK_DROPPED_FRACTION_BITS, "packed_exponent": [low, high],
                    "e8m0_max_finite_code": E8M0_MAX_FINITE, "reciprocal_scale_code_sum": E8M0_MAX_FINITE,
                },
            },
            "input_domain": {"nonfinite": "forbid"}, "output_domain": {"nonfinite": "forbid"},
        }


# Raw little-endian BF16 words indexed by the input encoding, from Penguin
# 6184baa rtl-math. check_tables.py compares each against atlas-torchao eea3fae.
TABLES = {
    "sin": ("sin", "4d79d2af9d2cf5fe6f843356e3fd35dd76414dbd6990c2666c2ddda4b1e9e925"),
    "cos": ("cos", "0e3fd07a75e0c0dd99727787e388a956fb74b2493da2dc5a47116796692e754d"),
    "tanh": ("tanh", "b3aa936ac8b5591f3cf38ded8b7d383b9c6729a3ab304d0b53f029af55accbc6"),
    "square": ("square", "6f08614d1fe61cbfd7b4f4275808cf1b5e79c4da403194fb08b9a98965ddba17"),
    "sqrt": ("sqrt", "7bd5222d1e3af2b82b6a5fc56c3c763fc8d1aa231bd8104790368c663148eed9"),
    "exp": ("exp", "2a7c2926e33679d733be4da69c15e9bdd790c9399dcefdbfaa4bc5059a34b59c"),
    "reciprocal": ("rcp", "c61286dc1754fcd6be2cb578042df5162395050ae300f064206863060e2c0109"),
}


def _reference(name):
    file, digest = TABLES[name]
    compressed = (Path(__spec__.origin).parent / "tables" / f"{file}.bin.xz").read_bytes()
    return {"format": "result", "rounding": "table", "operations": [name],
            "sha256": digest, "words_xz": b64encode(compressed).decode("ascii")}


# VMUL_BF16 restores the scale after the last readout. VADD_BF16 adds bias
# in f32 after the output cast, then keeps bits 31:16. Both canonicalize
# every NaN result, including negative NaNs, and preserve signed zeros.
NAN = 0x7fc0

def _pack(name, parameter, scale, **constants):
    """VFP8PACK rounds a BF16 fraction to three bits, ties to even, and subtracts the biased scale.

    A subnormal, NaN, or underflowing lane packs to zero, and any other excess to the largest finite code.
    """
    exponent, fraction = "(x >> 7 & 255)", "(x & 127)"
    kept = f"(({fraction} | 128) >> 4)"
    rounded = f"({kept} + ({fraction} >> 3 & (({fraction} & 7 | {kept} & 1) != 0)))"
    packed = f"({exponent} - {scale} + ({rounded} == 16) + 7)"
    zero = f"({exponent} == 0) | ({exponent} == 255) & ({fraction} != 0) | ({exponent} != 255) & ({packed} < 1)"
    code = f"126 if {exponent} == 255 else min({packed} * 8 | {rounded} & 7, 126)"
    return scalar(name, [("x", 16, False), parameter], [8, False], f"0 if {zero} else x >> 8 & 128 | ({code})", constants)


def _exponent():
    """floor(log2(|x|)) less the headroom, or the least i32 for a zero, infinite, or NaN lane, which no maximum takes."""
    magnitude, field = "(x & 32767)", "(x >> 7 & 255)"
    leading = f"{field} + 7"
    for bit in range(7, 0, -1):  # a subnormal has its leading one below bit 7
        leading = f"({bit} if {magnitude} < {1 << bit} else {leading})"
    return scalar("exponent", [("x", 16, False)], [32, True],
                  f"absent if ({field} == 255) | ({magnitude} == 0) else {leading} - {134 + SCALED_PACK_HEADROOM}",
                  {"absent": ABSENT})


def _power():
    """2 to the sum of two exponents, rounded to BF16. An absent one adds 0, and the sum wraps as the scalar core adds."""
    total = "((0 if left == absent else left) + (0 if right == absent else right) + half & 4294967295) - half"
    word = f"0 if {total} < -133 else ({total} + 127) * 128"
    for bit in range(7):  # a subnormal is one bit
        word = f"({1 << bit} if {total} == {bit - 133} else {word})"
    return scalar("power", [("left", 32, True), ("right", 32, True)], [16, False], f"32640 if {total} > 127 else {word}",
                  {"absent": ABSENT, "half": 1 << 31})


FUNCTIONS = {row["name"]: row for row in (
    scalar("relu", [("x", 16, False)], [16, False], "0 if x >= 32768 else x"),
    _pack("pack", ("code", 8, False), f"min(code, {E8M0_MAX_FINITE})"),
    _pack("pack_scaled", ("exponent", 32, True), "(min(max(exponent, low), high) + 127)",
          low=SCALE_EXPONENT_RANGE[0], high=SCALE_EXPONENT_RANGE[1]),
    _exponent(),
    _power(),
)}


def _function(operation, function, output, *, lane="result", **extra):
    return {"format": lane, "rounding": "function", "operations": [operation], "function": function,
            "output": output, **extra}


# Portable names for the lane equations of the vector unit.
ELEMENTWISE = {
    **{name: _reference(name) for name in TABLES},
    "peak": {"format": "result", "rounding": "exact", "operations": ["row_max_total_broadcast"]},
    "sum": {"format": "result", "rounding": "nearest_even", "nan": NAN, "operations": ["row_sum_f32_tree_broadcast"]},
    "maximum": {"format": "result", "rounding": "exact", "operations": ["maximum"]},
    "minimum": {"format": "result", "rounding": "exact", "operations": ["minimum"]},
    "subtract": {"format": "result", "rounding": "truncate", "nan": NAN, "operations": ["subtract"]},
    "scale": {"format": "result", "rounding": "nearest_even", "nan": NAN, "operations": ["multiply"]},
    "bias": {"format": "result", "rounding": "truncate", "nan": NAN, "operations": ["add"]},
    "relu": _function("clear_negative_bf16", "relu", "result"),
    "pack_fp8": _function("scaled_e4m3_rne", "pack", "operand"),
    "peak_exponent": _function("finite_peak_exponent", "exponent", "exponent", reduction="maximum"),
    "pack_scaled": _function("exponent_scaled_e4m3_rne", "pack_scaled", "operand"),
    "power_of_two": _function("power_of_two_bf16", "power", "result", lane="exponent"),
    "transpose": {"format": "operand", "rounding": "exact", "operations": ["transpose_e4m3"]},
}


def _reduction(**extra):
    return {"operand": "operand", "partial_sum": "partial_sum", "accumulator": "accumulator", "result": "result",
            "mac": None, "add": None, "readout": None, **extra}


def numerics(tile):
    math = AtlasMath(tile)
    return {
        "schema": "merlin.design.nums", "target": "atlas",
        "formats": {"operand": OPERAND, "partial_sum": ACCUMULATOR, "accumulator": ACCUMULATOR, "result": ACCUMULATOR,
                    "exponent": EXPONENT},
        "functions": FUNCTIONS,
        "reductions": {
            "fp8_bf16_systolic": _reduction(
                unsupported="FP8/BF16 matrix arithmetic is not implemented by the public integer reference."),
            "anchored_dot": _reduction(
                policy=math.mxu1, unsupported="Uses the anchored instruction oracle supplied by the backend."),
        },
        "policy": math.policy, "elementwise": ELEMENTWISE,
        "unresolved": ["Other vector numerics and application quality limits are not migrated."],
    }
