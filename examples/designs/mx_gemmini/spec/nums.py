"""MX products, lane precision and the layout of packed operands and results."""

from dataclasses import dataclass, replace
from types import MappingProxyType

from merlin.contracts import unsigned
from merlin.contracts.formulas import (
    UNKNOWN,
    Formula,
    Symbols,
    all_of,
    any_of,
    ceil_div,
    implies,
    maximum,
    negate,
    select,
)
from merlin.contracts.isa.equations import Equations
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.numerics import declarations as fmt
from merlin.contracts.numerics.blocks import E8M0, PackedFormat, PackedLayout
from merlin.contracts.numerics.declarations import LUT, Float, ScalarArithmetic
from merlin.contracts.numerics.scaled import (
    BlockProduct,
    BlockRounding,
    LanePrecision,
    LaneSchedule,
    ScaledDot,
    Truncate,
    first,
    next_,
    remaining,
)
from merlin.contracts.views import Numerics

from . import config
from .app import decoder_study
from .config import CONFIG, FP8_MESHES, PACKED_MESHES, PROJECTION, SCALE_BLOCK
from .isa_encoding import FULL_PRECISION, MX_FP4, MX_FP6, MX_FP8

FP8, FP6, FP4 = fmt.E4M3, fmt.E3M2, fmt.E2M1
BF16, FP32 = fmt.BF16, fmt.FP32
IDENTITY_SCALE = 0x3F800000  # Binary32.

E8M0_SCALE = E8M0(block=SCALE_BLOCK, minimum_absmax=2.0**-23)

# A nibble selects one of 16 FP6 values. The tile reference fits smaller groups.
FP6_TABLE = LUT(16, FP6.bits)
NATIVE_BOOK = FP6_TABLE.codebook(group_size=16, activation_fit="tensor", weight_fit="group", max_iterations=50)
TILE_BOOK = replace(NATIVE_BOOK, group_size=2, activation_fit="group")

PACKING = PackedLayout(activation="rows", weight="columns")
FP8_SINGLE = PackedFormat(
    "fp8", FP8, MX_FP8, elements_per_byte=1, decoder_meshes=FP8_MESHES, packing=PACKING,
    alternate=Float(e=5, m=2),
)
FP6_LUT = PackedFormat(
    "fp6", FP6, MX_FP6, elements_per_byte=2, decoder_meshes=PACKED_MESHES, packing=PACKING,
    native=NATIVE_BOOK, tile=TILE_BOOK, alternate=Float(e=2, m=3),
)
FP4_QUAD = PackedFormat(
    "fp4", FP4, MX_FP4, elements_per_byte=2, decoder_meshes=PACKED_MESHES, packing=PACKING,
)

RAW = "raw"
PACKED = "mx_packed_block_reference"
TILE_REFERENCE = "The block-scaled recurrence is evaluated by the typed tile reference."


class MxGemminiMath:
    """Truncate a * b before adding it to the sum.

    In each lane, R rounds to that lane's format, ties to even.
    The update is R(R(previous) + R(product)). Restore the block
    scale before accumulating tiles in BF16.
    """

    fp8 = Truncate(fraction_bits=3, flush_below_exp=-16, saturate=448)
    fp6 = Truncate(fraction_bits=3, saturate=448)
    fp4 = Truncate(fraction_bits=3)

    # Only the 16- and 32-lane meshes use a reduced-precision prefix.
    precision = LanePrecision(
        first(8, Float(e=4, m=4)),
        next_(2, Float(e=4, m=5)),
        next_(5, Float(e=4, m=6)),
        remaining(BF16),
    )
    lanes = (
        LaneSchedule((4, 8)),
        precision.schedule(16, 32, accumulator=BF16),
    )

    # mx_fp_math.h truncates bit 8. NearestFinder keeps it. The hardware
    # converter emits 0x7f before slicing a poisoned lane to its width.
    conversion = MappingProxyType({
        "spike": BlockRounding(magnitude_bits=8),
        "verilator": BlockRounding(magnitude_bits=9, poison=0x7F),
    })

    single = BlockProduct(
        "mx_fp8", FP8_SINGLE, fp8, engine="mx_fp8_block_reference",
        unsupported="MX block-scaled arithmetic uses the selected packed block contract. "
                    "The scalar integer reference does not evaluate it.",
    )
    quad = BlockProduct("mx_fp4", FP4_QUAD, fp4, PACKED, TILE_REFERENCE)
    indexed = BlockProduct("mx_fp6_lut", FP6_LUT, fp6, PACKED, TILE_REFERENCE)

    # FP4 packing rounds to E3M1 first. The multiplier still receives E2M1.
    dot = ScaledDot(
        accumulator=BF16, scale=E8M0_SCALE, intermediate=Float(e=3, m=1),
        lanes=lanes, conversion=conversion,
        direct=single, pairs=(indexed, quad),
        mixed_with=FP6_LUT, alternate_codecs_require="mx_flex_scales",
    )


DOT = MxGemminiMath.dot
SELECTED = DOT.select(PROJECTION)


# VpuMath.scala rounds a * 1 + b and a * b once to BF16, preserving subnormals.
# Only ADDS and MULS have qualified effects here. The VPU reuses Atlas exp,
# reciprocal and sqrt coefficients. MX zeros exp(x <= -128) and reciprocal underflow.
VPU = ScalarArithmetic(format=BF16, rounding="nearest_even", operations=("add", "multiply"))
DIRECT = VPU.lanes(adds="add", muls="multiply")


@dataclass(frozen=True)
class Code:
    """A format selector and the two modifiers that determine its physical representation."""

    format: Formula
    alternate: Formula
    lookup: Formula

    @property
    def direct(self) -> Formula:
        """A direct FP6 value occupies a whole byte. A lookup index takes a nibble."""
        return all_of(self.format == FP6_LUT.config_code, negate(self.lookup))

    @property
    def quad(self) -> Formula:
        """Two packed activations and two packed weights produce four products."""
        packed = any_of(self.format != FP8_SINGLE.config_code, self.alternate)
        return all_of(packed, negate(self.direct))

    @property
    def table_bits(self) -> Formula:
        indexed = all_of(self.format == FP6_LUT.config_code, self.lookup)
        return select(indexed, FP6.bits, FP8.bits)

    def accepts_table(self, base: Formula) -> Formula:
        """A nonzero table address forces the index decoder on this operand."""
        return implies(base != 0, all_of(self.lookup, self.format == FP6_LUT.config_code))

    def primary_fp8(self, *conditions: Formula) -> Formula:
        """FP8 output can contain sub-byte indices if the codebook remains enabled."""
        return all_of(self.format == FP8_SINGLE.config_code, negate(self.alternate), *conditions)


def bf16_rows_per_tile(dim: Formula, packed_a: Formula, packed_b: Formula) -> Formula:
    """A flat tile expands along each packed axis independently."""
    rows = dim * Symbols().bytes.bf16
    return rows * (1 + packed_a) * (1 + packed_b)


def scale_rows(tiles_i: Formula, packed_a: Formula) -> Formula:
    """Packed activations take one row each. Other activations share rows in pairs."""
    return select(packed_a, tiles_i, ceil_div(tiles_i, 2))


def output_pitch(*, full: Formula, bf16: Formula, packed: Formula) -> Formula:
    """Full accumulator readout overrides the configured output format."""
    v = Symbols()
    return select(v.full_c, full, select(v.bf16, bf16, packed))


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
        narrow_act=any_of(v.act_quad, v.A_lut != 0),
        narrow_type=any_of(v.weight_quad, v.B_lut != 0),
        shared=all_of(negate(v.narrow_act), negate(v.narrow_type)),
        ipair=negate(v.narrow_act), pair=negate(v.narrow_type),
    )

    lookups = (
        ("activation codebooks", v.A_lut, v.act_books, v.lut_bits_a),
        ("weight codebooks", v.B_lut, v.weight_books, v.lut_bits_b),
    )
    tables_valid = activation.accepts_table(v.A_lut), weight.accepts_table(v.B_lut)
    no_tables = v.A_lut == 0, v.B_lut == 0, negate(v.uselut)
    dim = v.DIM
    # MxGeom.W column groups occupy one physical accumulator row.
    fold = maximum(dim, v.sw.scale_block // config.ACCUMULATOR_GROUP) // dim
    bf16_rows_per_tile = bf16_rows_per_tile(dim, v.narrow_act, v.narrow_type)

    # One accumulator row holds a quad or four singles. The 16-lane store
    # groups four single-width column tiles into two complete chunks.
    singles_per_entry = config.ACCUMULATOR_GROUP ** 2
    accumulator_rows = select(v.narrow_type, dim, dim // singles_per_entry)
    singles = all_of(v.fmt_w == FP8_SINGLE.config_code, v.I % v.T == 0, v.J % 4 == 0)
    full_groups = all_of(
        dim == 16, v.fmt_a == v.fmt_w, negate(v.alt), negate(v.alt_w),
        negate(v.uselut), v.A_lut == 0, v.B_lut == 0, negate(v.reuse_tiled), negate(v.layernorm),
        any_of(v.fmt_w == FP4_QUAD.config_code, singles),
    )

    # Byte offsets for advancing one output tile along I or J.
    row = dim * v.C_stride
    pitches = Equations(
        quad_nd=select(v.pair, v.J, 2 * v.J),
        C_row_tile=output_pitch(full=2 * row, bf16=4 * row, packed=v.quad_nd * dim),
        C_col_tile=output_pitch(full=dim * dim // 2, bf16=4 * dim, packed=dim // 8),
        tag_paired=any_of(all_of(v.weight_quad, negate(v.act_quad)), v.shared),
        tag_split=any_of(v.act_quad, v.weight_quad, v.shared),
        P=(1 + v.tag_paired) * v.S,
    )

    store = Equations(byte_codes=byte_codes, tsplit=all_of(v.reuse_tiled, v.stores_spad, v.ipair, v.byte_codes))
    mirror = output.primary_fp8(negate(v.uselut))

    @classmethod
    def tables(cls, groups: Formula) -> Equations:
        """Activation codebooks span K. Weight codebooks can repeat for each complete block."""
        v = cls.v
        activation_rows = (v.I * cls.dim) << v.narrow_act
        weight_columns = (v.J * cls.dim) << v.narrow_type
        books = maximum(weight_columns >> v.G, 1)
        repeats = select(v.lut_per_k_block, groups, 1)
        return Equations(
            lut_bits_a=cls.activation.table_bits, lut_bits_b=cls.weight.table_bits,
            act_books=activation_rows >> v.G,
            weight_books=books * repeats,
        )

    # Scale storage must cover both the grouped and the packed plane.
    lanes = v.sw.mesh_dim
    scale_groups = v.scale_tiles_j * (1 + v.weight_quad) * lanes // v.sw.scale_block
    grouped_bytes = scale_groups * v.walk_rows * 2 * lanes
    packed_bytes = v.scale_tiles_j // 2 * v.scale_tiles_i * lanes
    # The row counter wraps at tiles_I - 1. With zero rows and live
    # columns, the writer can advance past the entire declared window.
    empty_rows = all_of(v.scale_tiles_i == 0, v.scale_tiles_j != 0)
    scales = Equations(
        walk_rows=scale_rows(v.scale_tiles_i, v.act_quad),
        walk_bytes=select(empty_rows, UNKNOWN, maximum(grouped_bytes, packed_bytes)),
    )


def numerics(dim: int = CONFIG.dim, projection: PackedFormat = SELECTED) -> Numerics:
    return DOT.contract(
        config.IMAGE.namespace, dim, projection, vector=BF16, zero_seed=(DOT.direct,),
        study=decoder_study(FP8_SINGLE, FP4_QUAD), raw_readout=RAW,
        lane_bits=BF16.bits, extra_formats={"reference": FP32, "packed_byte": unsigned(8), "scale_byte": unsigned(8)},
        unresolved=(
            "Lane-storage bits are a 16-bit container, not a uniform floating-point arithmetic format.",
            (
                "FP4/FP6 packing, scale application, BF16 rounding and whole-model quality need "
                "independent numerical qualification."
            ),
        ),
    )
