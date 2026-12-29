"""MX operand assignments, per-lane reduction precision and quality criteria.

``ELEMENTWISE`` is the arithmetic of the VPU on rows of eight BF16 lanes. A reduction fills its row with the result, and
``provenance/sources.json`` says where the tables come from. ``DIRECT`` names the rule of each operation without an immediate.
"""

from dataclasses import dataclass

from merlin.contracts import unsigned
from merlin.contracts.formulas import UNKNOWN, Formula, Symbols, all_of, any_of, ceil_div, maximum, negate
from merlin.contracts.isa.equations import Equations
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.numerics.blocks import BlockScale, PackedFormat, PackedLayout
from merlin.contracts.numerics.declarations import BinaryFloat, Codebook, ScalarArithmetic, bf16_tables, lane
from merlin.contracts.numerics.dot import direct_lanes
from merlin.contracts.numerics.scaled import BlockProduct, LaneSchedule, ScaledDot, Truncate
from merlin.contracts.views import Numerics

from .app import decoder_study
from .config import CONFIG, PROJECTION, SCALE_BLOCK
from .isa_encoding import FULL_PRECISION, MX_FP4, MX_FP6, MX_FP8


E4M3 = BinaryFloat("fp8.e4m3.raw", exponent_bits=4, fraction_bits=3, bias=7)
E5M2 = BinaryFloat("e5m2", exponent_bits=5, fraction_bits=2, bias=15)
E3M2 = BinaryFloat("e3m2", exponent_bits=3, fraction_bits=2, bias=3)
E2M3 = BinaryFloat("e2m3", exponent_bits=2, fraction_bits=3, bias=1)
E2M1 = BinaryFloat("e2m1", exponent_bits=2, fraction_bits=1, bias=1)
BF16 = BinaryFloat("bf16.raw", exponent_bits=8, fraction_bits=7, bias=127)
FP32 = BinaryFloat("fp32.raw", exponent_bits=8, fraction_bits=23, bias=127)
E8M0_BIAS, E8M0_EXPONENT_BITS = 127, 8

PACKING = PackedLayout(activation="rows", weight="columns")
FP8_SINGLE = PackedFormat("fp8", E4M3, MX_FP8, 1, (8, 16, 32), PACKING, alternate=E5M2)
FP6_LUT = PackedFormat(
    "fp6", E3M2, MX_FP6, 2, (4, 8, 16), PACKING, alternate=E2M3,
    native=Codebook(16, E3M2.bits, group_size=16, activation_fit="tensor", weight_fit="group", max_iterations=50),
    tile=Codebook(16, E3M2.bits, group_size=2, activation_fit="group", weight_fit="group", max_iterations=50),
)
FP4_QUAD = PackedFormat("fp4", E2M1, MX_FP4, 2, (4, 8, 16), PACKING)


@dataclass(frozen=True)
class Code:
    """A format selector and the two modifiers that determine its physical representation."""

    format: Formula
    alternate: Formula
    lookup: Formula

    @property
    def direct(self) -> Formula:
        return all_of(self.format == FP6_LUT.config_code, negate(self.lookup))

    @property
    def quad(self) -> Formula:
        packed = any_of(self.format != FP8_SINGLE.config_code, self.alternate)
        return all_of(packed, negate(self.direct))

    @property
    def table_bits(self) -> Formula:
        encoded = all_of(self.format == FP6_LUT.config_code, self.lookup)
        return FP6_LUT.operand.bits * encoded + FP8_SINGLE.operand.bits * (1 - encoded)

    def primary_fp8(self, *conditions: Formula) -> Formula:
        """FP8 output can contain sub-byte indices if the codebook remains enabled."""
        return all_of(self.format == FP8_SINGLE.config_code, negate(self.alternate), *conditions)


class Packing:
    """Packing equations shared by host readout, matrix products and convolution."""

    v = Symbols()
    activation = Code(v.fmt_a, v.alt, v.uselut)
    weight = Code(v.fmt_w, v.alt_w, v.uselut)
    output = Code(v.out_format, v.alt, v.uselut)
    separate = any_of(v.bf16, output.primary_fp8(), output.direct)
    byte_codes = any_of(output.direct, output.primary_fp8(UNKNOWN))

    @classmethod
    def formats(cls, mode: Fields) -> Equations:
        """Decode the retained format bits. The weight path can invert the alternate flag."""
        v = cls.v
        return Equations(
            fmt_a=mode.a_format, fmt_w=mode.b_format, alt=mode.alt_format, uselut=mode.lut,
            alt_w=(mode.alt_format + mode.weight_alt_xor) % 2, out_format=mode.out_format,
            act_quad=cls.activation.quad, weight_quad=cls.weight.quad,
            bf16=v.out_format == FULL_PRECISION, beat=(1 + v.bf16) * v.sw.mesh_dim * v.bytes.bf16,
        )

    # Pairs occupy one iteration. A lookup table forces a packed index.
    pairing = Equations(
        narrow_act=any_of(v.act_quad, v.A_lut != 0), narrow_type=any_of(v.weight_quad, v.B_lut != 0),
        shared=all_of(negate(v.narrow_act), negate(v.narrow_type)),
        ipair=negate(v.narrow_act), pair=negate(v.narrow_type),
    )

    # Byte pitches of adjacent output tiles depend on both operand formats.
    D = v.DIM
    narrow_row = v.bf16 * 4 * D * v.C_stride + (1 - v.bf16) * v.quad_nd * D
    narrow_col = v.bf16 * 4 * D + (1 - v.bf16) * D // 8
    pitches = Equations(
        quad_nd=v.pair * v.J + (1 - v.pair) * 2 * v.J,
        C_row_tile=v.full_c * 2 * D * v.C_stride + (1 - v.full_c) * narrow_row,
        C_col_tile=v.full_c * D * D // 2 + (1 - v.full_c) * narrow_col,
        tag_paired=any_of(all_of(v.weight_quad, negate(v.act_quad)), v.shared),
        tag_split=any_of(v.act_quad, v.weight_quad, v.shared),
        P=(1 + v.tag_paired) * v.S,
    )

    @classmethod
    def tables(cls, groups: Formula) -> Equations:
        """Activation codebooks span K. Weight codebooks can repeat for each complete block."""
        v = cls.v
        books = maximum(v.J * cls.D << v.narrow_type >> v.G, 1)
        repeats = v.lut_per_k_block * groups + (1 - v.lut_per_k_block)
        return Equations(
            lut_bits_a=cls.activation.table_bits, lut_bits_b=cls.weight.table_bits,
            act_books=v.I * cls.D << v.narrow_act >> v.G, weight_books=books * repeats,
        )

    # Scale storage must cover both the grouped and the packed plane.
    lanes = v.sw.mesh_dim
    groups = v.scale_tiles_j * (1 + v.weight_quad) * lanes // v.sw.scale_block
    scales = Equations(
        walk_rows=(1 - v.act_quad) * ceil_div(v.scale_tiles_i, 2) + v.act_quad * v.scale_tiles_i,
        walk_bytes=maximum(groups * v.walk_rows * 2 * lanes, v.scale_tiles_j // 2 * v.scale_tiles_i * lanes),
    )


E8M0_SCALE = BlockScale(
    elements=SCALE_BLOCK, bias=E8M0_BIAS, minimum_absmax=2.0**-23,
    nonfinite_code=(1 << E8M0_EXPONENT_BITS) - 1,
)


# VpuMath.scala implements ADDS as a*1+b and MULS as a*b with HardFloat
# rounding once to BF16. These are strict operations, including subnormals.
SCALAR_VPU_ARITHMETIC = ScalarArithmetic(format=BF16, rounding="nearest_even", operations=("add", "multiply"))
HARDFLOAT_NAN = 0x7FC0

ELEMENTWISE = dict(
    scalar_bf16=SCALAR_VPU_ARITHMETIC.record("bf16"),
    **{name: lane(name, format="bf16", rounding="nearest_even", nan=HARDFLOAT_NAN) for name in ("add", "subtract", "multiply")},
    maximum=lane("maximum", format="bf16"),
    row_maximum=lane("row_max_total_broadcast", format="bf16"),
    row_sum=lane("row_sum_f32_tree_broadcast", format="bf16", rounding="nearest_even", nan=HARDFLOAT_NAN),
    **bf16_tables(
        format="bf16",
        exp="bef18c66d85d243adcc00e195886204f658a09641e9ead73bfa1bf87eea2caa8",
        reciprocal="3afcfb6444f4cfb1294539129d5e7f33028e83d74b41e39be2daff552ddd3bb3",
        rsqrt="7badbc5277c26e3ef3329c52dbfcfd35000ef98bdeb69ceba98a3da7b3873db4",
    ),
)
DIRECT = direct_lanes(ELEMENTWISE, "add", "maximum", "exp", "reciprocal", "rsqrt", "row_sum", sub="subtract", mul="multiply",
                      row_max="row_maximum")


FP8_PRODUCT = "mx_fp8"
FP4_PRODUCT = "mx_fp4"
LUT_PRODUCT = "mx_fp6_lut"
PACKED = "mx_packed_block_reference"
TILE_REFERENCE = "The block-scaled recurrence is evaluated by the typed tile reference."

DOT = ScaledDot(
    accumulator=BF16,
    scale=E8M0_SCALE,
    # Each group gives a lane count, exponent width and fraction width. The tail uses BF16.
    lanes=(
        LaneSchedule((4, 8)),
        LaneSchedule((16, 32), groups=((8, 4, 4), (2, 4, 5), (5, 4, 6))),
    ),
    direct=BlockProduct(
        FP8_PRODUCT, FP8_SINGLE, Truncate(3, flush_below_exp=-16, saturate=448),
        engine="mx_fp8_block_reference",
        unsupported="MX block-scaled arithmetic uses the selected packed block contract. "
                    "The scalar integer reference does not evaluate it.",
    ),
    pairs=(
        BlockProduct(LUT_PRODUCT, FP6_LUT, Truncate(3, saturate=448), PACKED, TILE_REFERENCE),
        BlockProduct(FP4_PRODUCT, FP4_QUAD, Truncate(3), PACKED, TILE_REFERENCE),
    ),
    intermediate=(3, 1),  # Round to E3M1 before packing FP4.
    mixed_with=FP6_LUT,
    alternate_codecs_require="mx_flex_scales",
)
SELECTED = DOT.select(PROJECTION)


def numerics(dim: int = CONFIG.dim, projection: PackedFormat = SELECTED) -> Numerics:
    return DOT.contract(
        "mx_gemmini", dim, projection, vector=BF16, zero_seed=(DOT.direct,),
        study=decoder_study(FP8_SINGLE, FP4_QUAD),
        lane_bits=16, extra_formats={"reference": FP32, "packed_byte": unsigned(8), "scale_byte": unsigned(8)},
        elementwise=ELEMENTWISE,
        unresolved=(
            "Lane-storage bits are a 16-bit container, not a uniform floating-point arithmetic format.",
            "FP4/FP6 packing, scale application, BF16 rounding and whole-model quality need "
            "independent numerical qualification.",
        ),
    )
