"""Atlas lane equations for FP8 conversion and BF16 matrix accumulation."""

from dataclasses import dataclass
from typing import Annotated

from merlin.contracts import signed, unsigned
from merlin.contracts.formulas import Formula, maximum, minimum, select
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import word_equation
from merlin.contracts.numerics.declarations import (
    BinaryFloat, bf16_tables, external_reduction, lane, lane_function, sequential_reduction,
)
from merlin.contracts.numerics.rows import ClampedExp, Normalization, TanhGELU, phase, residual_add
from merlin.contracts.views import Numerics, Record

from .config import CONFIG

E4M3 = BinaryFloat("fp8.e4m3.raw", exponent_bits=4, fraction_bits=3, bias=7)
FP32 = BinaryFloat("fp32.raw", exponent_bits=8, fraction_bits=23, bias=127)
BF16 = BinaryFloat("bf16.raw", exponent_bits=8, fraction_bits=7, bias=127)
OPERAND, ACCUMULATOR = E4M3.record(), BF16.record()
# Encoded BF16 constants. Clamp exp inputs at -128 to prevent wrap on masked lanes.
EXP = ClampedExp(floor=0xc300, zero=0, one=0x3f80, max_identity=0xff80)
GELU = TanhGELU(cubic=0x3d37, scale=0x3f4c, one=0x3f80, half=0x3f00)  # 0.044715 and sqrt(2/pi)
NORM = Normalization(zero=0)
# Numerical witnesses for checking a row result. The compiler chooses its implementation.
ROW_EQUATIONS = (phase, EXP.sigmoid, EXP.silu, GELU.gelu_tanh, residual_add,
                 NORM.rms_norm, NORM.layer_norm, EXP.softmax)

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
PACK_DROPPED_FRACTION_BITS = BF16.fraction_bits - E4M3.fraction_bits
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
    def relu_bf16(x: int) -> int:
        return 0 if x & 0x8000 else x

    @staticmethod
    def exact_pack(value: int, scale: int) -> bool:
        """BF16 values that pack exactly into the compiler's normal E4M3 range."""
        exponent = (value >> BF16.fraction_bits) & ((1 << BF16.exponent_bits) - 1)
        packed_exponent = exponent - scale
        low, high = PACK_EXPONENT_RANGE
        normal = 0 < exponent < 255 and low <= packed_exponent <= high
        dropped = (1 << PACK_DROPPED_FRACTION_BITS) - 1
        return scale <= E8M0_MAX_FINITE and (value == 0 or (normal and (value & dropped) == 0))

    @staticmethod
    def readout_fp32(value: int) -> int:
        """BF16 bits widen to FP32 bits 31:16."""
        return value << 16

    @property
    def mxu1(self) -> Record:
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
            **sequential_reduction(cadence="per_instruction"),
            "accumulation": {"instruction_k": self.tile, "alignment": "truncating", "overflow": "wrap_i32",
                             "normalization": "short_sum", "continuation": "seed_previous_bf16",
                             "readout": "bf16_rne", "tail": "positive_zero"},
        }

    @property
    def policy(self) -> Record:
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
            **sequential_reduction(cadence="per_step"),
            "conversion_contract": {
                "bf16_readout": {"result": FP32.name, "rule": "preserve BF16 bits in FP32 bits 31:16"},
                "bf16_pack_exact": {
                    "allow_positive_zero": True, "bf16_exponent": [1, 254],
                    "bf16_fraction_low_zero_bits": PACK_DROPPED_FRACTION_BITS, "packed_exponent": [low, high],
                    "e8m0_max_finite_code": E8M0_MAX_FINITE, "reciprocal_scale_code_sum": E8M0_MAX_FINITE,
                },
            },
            "input_domain": {"nonfinite": "forbid"}, "output_domain": {"nonfinite": "forbid"},
        }


# VMUL_BF16 restores the scale after the last readout. VADD_BF16 adds bias
# in f32 after the output cast, then keeps bits 31:16. Both canonicalize
# every NaN result, including negative NaNs, and preserve signed zeros.
NAN = 0x7fc0

Byte = Annotated[Formula, unsigned(8)]
Word = Annotated[Formula, unsigned(16)]
Exponent = Annotated[Formula, EXPONENT]


@word_equation
def relu(x: Word) -> Word:
    return select(x >= 0x8000, 0, x)


def _pack(x: Formula, scale: Formula, keep_480: bool = False) -> Formula:
    """Round BF16 to E4M3, ties to even. Flush underflow and clamp overflow."""
    exponent, fraction = BF16.exponent(x), BF16.fraction(x)
    rounded = BF16.round_significand(x, E4M3, rounding="rne")
    packed = exponent - scale + (rounded == 1 << (E4M3.fraction_bits + 1)) + E4M3.bias
    nan = (exponent == 255) & (fraction != 0)
    underflow = (exponent != 255) & (packed < 1)
    finite = packed * (1 << E4M3.fraction_bits) | E4M3.fraction(rounded)
    finite = select(packed > 15, 126, finite) if keep_480 else minimum(finite, 126)
    code = select(exponent == 255, 126, finite)
    return select((exponent == 0) | nan | underflow, 0, (x >> 8 & 128) | code)


@word_equation
def pack(x: Word, code: Byte) -> Byte:
    return _pack(x, minimum(code, E8M0_MAX_FINITE))


@word_equation
def narrow(x: Word, code: Byte) -> Byte:
    return _pack(x, 254 - minimum(code, E8M0_MAX_FINITE), keep_480=True)


@word_equation
def unpack(x: Byte, code: Byte) -> Word:
    sign = (x & 128) * 256
    exponent, fraction = E4M3.exponent(x), E4M3.fraction(x)
    biased = exponent - E4M3.bias + minimum(code, E8M0_MAX_FINITE)
    zero = (exponent == 0) | ((exponent == 15) & (fraction == 7)) | (biased <= 0)
    return sign | select(zero, 0, select(biased >= 255, 0x7f7f, (biased * 128) | (fraction * 16)))


@word_equation
def pack_scaled(x: Word, exponent: Exponent) -> Byte:
    low, high = SCALE_EXPONENT_RANGE
    return _pack(x, minimum(maximum(exponent, low), high) + 127)


@word_equation
def exponent(x: Word) -> Exponent:
    """Find the leading one. Ignore zero, infinity and NaN in maximum reductions."""
    magnitude, field = x & 32767, BF16.exponent(x)
    leading = field + 7
    for bit in range(7, 0, -1):
        leading = select(magnitude < 1 << bit, bit, leading)
    return select((field == 255) | (magnitude == 0), ABSENT, leading - (134 + SCALED_PACK_HEADROOM))


@word_equation
def power(left: Exponent, right: Exponent) -> Word:
    """Wrap the sum at 32 bits, then encode its power of two as BF16."""
    a = select(left == ABSENT, 0, left)
    b = select(right == ABSENT, 0, right)
    total = ((a + b + (1 << 31)) & 0xffffffff) - (1 << 31)
    word = select(total < (Formula.constant(0) - 133), 0, (total + 127) * 128)
    for bit in range(7):
        word = select(total == (Formula.constant(0) - (133 - bit)), 1 << bit, word)
    return select(total > 127, 0x7f80, word)


FUNCTIONS = {row["name"]: row for row in (relu, pack, pack_scaled, exponent, power, narrow, unpack)}


# Penguin rtl-math 6184baa. The square and square-root tables give the same
# word for both signs of every input, including negative zero and NaN words.
TABLES = bf16_tables(
    sign_insensitive=("square", "sqrt"),
    exp="2a7c2926e33679d733be4da69c15e9bdd790c9399dcefdbfaa4bc5059a34b59c",
    reciprocal="c61286dc1754fcd6be2cb578042df5162395050ae300f064206863060e2c0109",
    square="6f08614d1fe61cbfd7b4f4275808cf1b5e79c4da403194fb08b9a98965ddba17",
    sqrt="7bd5222d1e3af2b82b6a5fc56c3c763fc8d1aa231bd8104790368c663148eed9",
    tanh="b3aa936ac8b5591f3cf38ded8b7d383b9c6729a3ab304d0b53f029af55accbc6",
    sin="4d79d2af9d2cf5fe6f843356e3fd35dd76414dbd6990c2666c2ddda4b1e9e925",
    cos="0e3fd07a75e0c0dd99727787e388a956fb74b2493da2dc5a47116796692e754d",
    exp2="5e3f0205d1ea7112de5cb0579c6940c01cba4be054aaf3c407325c81911c90c7",
    cube="8c1b2ee7b0ff3607f0f8beeea65a102f8dc7c58982fab8090ff291016833625d",
    log2="0a375259239eacf82dfb86f7ff3ecd258e6ac41402adacfe28347dbb4aea7a6a",
)

ELEMENTWISE = dict(
    relu=lane_function("clear_negative_bf16", "relu", "result"),
    pack_fp8=lane_function("scaled_e4m3_rne", "pack", "operand"),
    peak=lane("row_max_total_broadcast"),
    sum=lane("row_sum_f32_tree_broadcast", rounding="nearest_even", nan=NAN),
    maximum=lane("maximum"),
    minimum=lane("minimum"),
    subtract=lane("subtract", rounding="truncate", nan=NAN),
    scale=lane("multiply", rounding="nearest_even", nan=NAN),
    bias=lane("add", rounding="truncate", nan=NAN),
    **TABLES,
    peak_exponent=lane_function("finite_peak_exponent", "exponent", "exponent", reduction="maximum"),
    pack_scaled=lane_function("exponent_scaled_e4m3_rne", "pack_scaled", "operand"),
    power_of_two=lane_function("power_of_two_bf16", "power", "result", input_format="exponent"),
    transpose=lane("transpose_e4m3", format="operand"),
)


# Only single-instruction rules belong here. Several software mappings are composite programs.
DIRECT = {key: dict(rule=key) for key in (*TABLES, "relu", "maximum", "minimum", "transpose")}
DIRECT.update(
    add=dict(rule="bias"), sub=dict(rule="subtract"), mul=dict(rule="scale"),
    row_sum=dict(rule="sum"), row_max=dict(rule="peak"),
    row_min=lane("row_min_total_broadcast"),
    column_min=dict(lane("column_min_total_broadcast"), vertical_input=True, vertical_output=True),
    column_max=dict(lane("column_max_total_broadcast"), vertical_input=True, vertical_output=True),
    column_sum=dict(lane("column_sum_f32_sequential", rounding="truncate"), vertical_input=True, vertical_output=True),
    fp8_pack=dict(rule="pack_fp8", vertical_input=True),
    fp8_unpack=dict(lane_function("widen", "unpack", "result", input_format="operand"), vertical_output=True),
    seed_fp8=lane_function("widen", "unpack", "result", input_format="operand"),
    narrow_fp8=lane_function("narrow", "narrow", "operand"),
)
for kind in ("fill_all", "fill_row", "fill_col", "fill_one"):
    DIRECT[kind] = lane(kind)


SYSTOLIC = "fp8_bf16_systolic"
TREE = "anchored_dot"


def numerics(tile: int = CONFIG.tile) -> Numerics:
    math = AtlasMath(tile)
    return numerical_contract(
        "atlas",
        formats=dict(operand=OPERAND, partial_sum=ACCUMULATOR, accumulator=ACCUMULATOR,
                     result=ACCUMULATOR, exponent=EXPONENT),
        functions=FUNCTIONS,
        reductions={
            SYSTOLIC: external_reduction(
                unsupported="FP8/BF16 matrix arithmetic is not implemented by the public integer reference."),
            TREE: external_reduction(
                policy=math.mxu1, unsupported="Uses the anchored instruction oracle supplied by the backend."),
        },
        policy=math.policy,
        elementwise=ELEMENTWISE,
        unresolved=("Other vector numerics and application quality limits are not migrated.",),
    )
