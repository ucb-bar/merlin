"""Atlas lane equations for FP8 conversion and BF16 matrix accumulation."""

from dataclasses import dataclass
from typing import Annotated

from merlin.contracts import signed, unsigned
from merlin.contracts.formulas import Formula, maximum, minimum, select
from merlin.contracts.numerics import declarations as fmt
from merlin.contracts.numerics import numerical_contract, rows
from merlin.contracts.numerics.arithmetic import word_equation
from merlin.contracts.numerics.declarations import lane, lane_function
from merlin.contracts.numerics.dot import NarrowDot, Vertical, direct_lanes
from merlin.contracts.views import Numerics, Record

from .config import CONFIG, IMAGE, TILE

E4M3, BF16, FP32 = fmt.E4M3, fmt.BF16, fmt.FP32
SYSTOLIC = "fp8_bf16_systolic"
TREE = "anchored_dot"
EXPONENT_BITS = 32
EXPONENT = signed(EXPONENT_BITS)

# MXU0 admits normal operand exponents 1–15 and signed zeros, flushing subnormals. Field 15 reaches
# ±448, and the E4M3FN NaN codes 0x7F and 0xFF stay outside. The multiplier decodes every nonzero
# field alike (sp26-fp-units 9a0cc09 E4M3Mul.scala, under atlas-npu 0079c054), so 0x7F would multiply as 480.
DOT = NarrowDot(
    operand=E4M3, accumulator=BF16, readout=FP32,
    max_code=0x7e, scale_bits=8, pack_exponents=(-6, 7),
)
E8M0_ONE = BF16.bias
E8M0_MAX_FINITE = DOT.max_scale
# The exponent of the largest E4M3 binade. A pack that is scaled at run time takes its peak exponent less this.
FP8_MAX_EXP = (1 << E4M3.exponent_bits) - 1
SCALED_PACK_HEADROOM = FP8_MAX_EXP - E4M3.bias
ABSENT = -(1 << (EXPONENT_BITS - 1))  # the exponent of a tile with no finite nonzero lane


@dataclass(frozen=True)
class AtlasMath:
    """Both engines consume E4M3 tiles and return BF16 sums.

    MXU0 rounds once per processing element. MXU1 aligns all products
    and the seed to a common exponent before integer addition.
    """
    tile: int

    def __post_init__(self) -> None:
        if type(self.tile) is not int or self.tile != TILE:
            raise ValueError("no numerical profile for this tile width")

    @property
    def mxu0(self) -> Record:
        """Round the running sum at every MXU0 PE."""
        return DOT.rounded_mac(flush_subnormals=True, signed_zero=True)

    @property
    def mxu1(self) -> Record:
        """npu-model b97b2f5 rtl_math.ipt_row, anchored integer sum with a rounded seed.

        Use the default guard bit above the K products and seed. For K = 32,
        the anchor is seven bits above the largest nonzero exponent. Restore
        the scale only after the last readout.
        """
        # InnerProductTreeParams and E4M3ProdFmt include the leading product bit.
        product_bits = 2 * (1 + E4M3.fraction_bits)
        headroom = (self.tile + 1).bit_length() + 1
        width = product_bits + headroom + 17
        return DOT.anchored_sum(instruction_k=self.tile, headroom_bits=headroom, wrap_bits=width, version=47)


Byte = Annotated[Formula, unsigned(E4M3.bits)]
Word = Annotated[Formula, unsigned(BF16.bits)]
Scale = Annotated[Formula, unsigned(DOT.scale_bits)]
Exponent = Annotated[Formula, EXPONENT]


# Magnitudes exclude the sign. The exponent field of all ones marks BF16 specials.
FP8_SIGN = 1 << (E4M3.bits - 1)
BF16_SIGN = 1 << (BF16.bits - 1)
SIGN_SHIFT = BF16.bits - E4M3.bits
BF16_SPECIAL = (1 << BF16.exponent_bits) - 1
BF16_UNIT = 1 << BF16.fraction_bits
BF16_INFINITY = BF16_SPECIAL * BF16_UNIT
BF16_MAX_FINITE = BF16_INFINITY - 1
FP8_UNIT = 1 << E4M3.fraction_bits


@word_equation
def relu(x: Word) -> Word:
    return select(x >= BF16_SIGN, 0, x)


def _pack(x: Formula, scale: Formula, *, keep_480: bool = False) -> Formula:
    """Round BF16 to E4M3, ties to even. Flush underflow and clamp overflow."""
    exponent = BF16.exponent(x)
    rounded = BF16.round_significand(x, E4M3, rounding="rne")
    carry = rounded == 2 * FP8_UNIT
    biased = exponent - scale + carry + E4M3.bias
    code = biased * FP8_UNIT | E4M3.fraction(rounded)

    # Narrowing keeps the top binade intact. Packing also clamps its last code.
    if keep_480:
        finite = select(biased > FP8_MAX_EXP, DOT.max_code, code)
    else:
        finite = minimum(code, DOT.max_code)

    special = exponent == BF16_SPECIAL
    nan = special & (BF16.fraction(x) != 0)
    underflow = (exponent != BF16_SPECIAL) & (biased < 1)
    zero = (exponent == 0) | nan | underflow
    sign = (x >> SIGN_SHIFT) & FP8_SIGN
    magnitude = select(special, DOT.max_code, finite)
    return select(zero, 0, sign | magnitude)


@word_equation
def pack(x: Word, code: Scale) -> Byte:
    """VFP8PACK divides by the scale and clamps the magnitude to 448."""
    return _pack(x, minimum(code, E8M0_MAX_FINITE))


@word_equation
def narrow(x: Word, code: Scale) -> Byte:
    """VMATPOP_FP8 multiplies by the scale and keeps the top code in the last binade."""
    return _pack(x, E8M0_MAX_FINITE - minimum(code, E8M0_MAX_FINITE), keep_480=True)


@word_equation
def unpack(x: Byte, code: Scale) -> Word:
    """VFP8UNPACK restores the scale. VMATPUSH_AFP8 supplies a scale of one."""
    sign = (x & FP8_SIGN) * (1 << SIGN_SHIFT)
    exponent, fraction = E4M3.exponent(x), E4M3.fraction(x)
    biased = exponent - E4M3.bias + minimum(code, E8M0_MAX_FINITE)
    nan = (exponent == FP8_MAX_EXP) & (fraction == FP8_UNIT - 1)
    zero = (exponent == 0) | nan | (biased <= 0)
    magnitude = biased * BF16_UNIT | fraction * (1 << DOT.dropped)
    finite = select(biased >= BF16_SPECIAL, BF16_MAX_FINITE, magnitude)
    return sign | select(zero, 0, finite)


@word_equation
def pack_scaled(x: Word, exponent: Exponent) -> Byte:
    low, high = DOT.scale_range
    return _pack(x, minimum(maximum(exponent, low), high) + BF16.bias)


@word_equation
def exponent(x: Word) -> Exponent:
    """Find the leading one. Ignore zero, infinity and NaN in maximum reductions."""
    magnitude, field = x & (BF16_SIGN - 1), BF16.exponent(x)
    leading = field + BF16.fraction_bits
    for bit in range(BF16.fraction_bits, 0, -1):
        leading = select(magnitude < 1 << bit, bit, leading)
    bias = BF16.bias + BF16.fraction_bits + SCALED_PACK_HEADROOM
    return select((field == BF16_SPECIAL) | (magnitude == 0), ABSENT, leading - bias)


@word_equation
def power(left: Exponent, right: Exponent) -> Word:
    """Wrap the sum at 32 bits, then encode its power of two as BF16."""
    a = select(left == ABSENT, 0, left)
    b = select(right == ABSENT, 0, right)
    sign = 1 << (EXPONENT_BITS - 1)
    mask = (1 << EXPONENT_BITS) - 1
    total = ((a + b + sign) & mask) - sign
    # The least subnormal is 2^-133. Each higher subnormal moves its one bit left.
    depth = BF16.bias + BF16.fraction_bits - 1
    zero = Formula.constant(0)
    word = select(total < zero - depth, 0, (total + BF16.bias) * BF16_UNIT)
    for bit in range(BF16.fraction_bits):
        word = select(total == zero - (depth - bit), 1 << bit, word)
    return select(total > BF16.bias, BF16_INFINITY, word)


FUNCTIONS = {row["name"]: row for row in (relu, pack, pack_scaled, exponent, power, narrow, unpack)}


# Penguin rtl-math 6184baa. Each reference records final outputs for all BF16 inputs.
# Square and sqrt ignore the sign even for zero and NaN. Inside the VPU the
# Q1.16 coefficients have just 32 entries for exp and 128 each for reciprocal and sqrt.
TABLES = fmt.BF16_LUT.references(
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

# VMUL_BF16 restores the scale after the last readout. VADD_BF16 adds bias
# in FP32 after the output cast, then keeps bits 31:16. Both canonicalize
# every NaN result, including negative NaNs, and preserve signed zeros.
NAN = 0x7fc0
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
WIDEN = lane_function("widen", "unpack", "result", input_format="operand")
DIRECT = direct_lanes(
    ELEMENTWISE, *TABLES, "relu", "maximum", "minimum", "transpose",
    add="bias", sub="subtract", mul="scale", row_sum="sum", row_max="peak",
    row_min=lane("row_min_total_broadcast"),
    column_min=Vertical(lane("column_min_total_broadcast")),
    column_max=Vertical(lane("column_max_total_broadcast")),
    column_sum=Vertical(lane("column_sum_f32_sequential", rounding="truncate")),
    fp8_pack=Vertical("pack_fp8", ports="input"), fp8_unpack=Vertical(WIDEN, ports="output"),
    seed_fp8=WIDEN, narrow_fp8=lane_function("narrow", "narrow", "operand"),
    **{kind: lane(kind) for kind in ("fill_all", "fill_row", "fill_col", "fill_one")},
)


# Encoded BF16 constants. Clamp exp inputs at -128 to prevent wrap on masked lanes.
EXP = rows.ClampedExp(floor=0xc300, zero=0, one=0x3f80, max_identity=0xff80)
GELU = rows.TanhGELU(cubic=0x3d37, scale=0x3f4c, one=0x3f80, half=0x3f00)  # 0.044715 and sqrt(2/pi)
NORM = rows.Normalization(zero=0)
# Numerical witnesses for checking a row result. The compiler chooses its implementation.
ROW_EQUATIONS = (rows.phase, EXP.sigmoid, EXP.silu, GELU.gelu_tanh, rows.residual_add,
                 NORM.rms_norm, NORM.layer_norm, EXP.softmax)


def numerics(tile: int = CONFIG.tile) -> Numerics:
    math = AtlasMath(tile)
    return numerical_contract(
        IMAGE.namespace,
        formats={
            "operand": E4M3, "partial_sum": BF16, "accumulator": BF16,
            "result": BF16, "exponent": EXPONENT,
        },
        functions=FUNCTIONS,
        reductions={
            SYSTOLIC: fmt.external_reduction(
                unsupported="FP8/BF16 matrix arithmetic is not implemented by the public integer reference."),
            TREE: fmt.external_reduction(
                policy=math.mxu1, unsupported="Uses the anchored instruction oracle supplied by the backend."),
        },
        policy=math.mxu0,
        elementwise=ELEMENTWISE,
        unresolved=("Other vector numerics and application quality limits are not migrated.",),
    )
