"""MX products, lane precision and the layout of packed operands and results."""

from dataclasses import replace
from types import MappingProxyType
from typing import ClassVar

from merlin.contracts import formulas, unsigned
from merlin.contracts.formulas import Formula, all_of, implies, select
from merlin.contracts.isa.equations import Equations
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.numerics import declarations as fmt
from merlin.contracts.numerics import scaled
from merlin.contracts.numerics.blocks import E8M0, PackedFormat, PackedLayout
from merlin.contracts.numerics.declarations import LUT, Float, ScalarArithmetic, Term
from merlin.contracts.numerics.dot import LaneSequence, direct_lanes
from merlin.contracts.numerics.scaled import BlockProduct
from merlin.contracts.views import Numerics, Record

from . import config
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

E4M4 = Float(e=4, m=4)
E4M5 = Float(e=4, m=5)
E4M6 = Float(e=4, m=6)
prefix = (E4M4,) * 8 + (E4M5,) * 2 + (E4M6,) * 5


def lane_precision(dim: int) -> tuple[fmt.BinaryFloat, ...]:
    if dim <= 8:
        return (BF16,) * dim
    return prefix + (BF16,) * (dim - len(prefix))


def accumulate(
    a: tuple[Term, ...], b: tuple[Term, ...], scale_a: Term, scale_b: Term,
    previous: Term, truncate: scaled.Truncate,
) -> Term:
    """One ordered dot on decoded operands. The two scales are shared across a block."""
    partial = Term(0)
    for k, precision in enumerate(lane_precision(len(a))):
        product = truncate(a[k] * b[k])
        x = precision.round(partial)
        y = precision.round(product)
        partial = precision.round(x + y)

    scaled_sum = BF16.round(partial * scale_a * scale_b)
    return BF16.round(previous + scaled_sum)


# mx_fp_math.h truncates bit 8. NearestFinder keeps it. The hardware
# converter emits 0x7f before slicing a poisoned lane to its width.
conversion = MappingProxyType({
    "spike": scaled.BlockRounding(magnitude_bits=8),
    "verilator": scaled.BlockRounding(magnitude_bits=9, poison=0x7F),
})

fp8_dot = BlockProduct("mx_fp8", FP8_SINGLE, scaled.Truncate(fraction_bits=3, flush_below_exp=-16, saturate=448))
fp4_dot = BlockProduct("mx_fp4", FP4_QUAD, scaled.Truncate(fraction_bits=3))
fp6_lut_dot = BlockProduct("mx_fp6_lut", FP6_LUT, scaled.Truncate(fraction_bits=3, saturate=448))

# FP4 packing rounds to E3M1 first. The multiplier still receives E2M1.
dot = scaled.ScaledDot(
    operation="block_scaled_product", accumulator=BF16, scale=E8M0_SCALE, intermediate=Float(e=3, m=1),
    accumulate=accumulate, conversion=conversion, direct=fp8_dot, pairs=(fp6_lut_dot, fp4_dot),
    mixed_with=FP6_LUT, alternate_codecs_require="mx_flex_scales",
)
SELECTED = dot.select(PROJECTION)
quantize_fp8 = dot.quantizer(FP8_SINGLE, "operand", finite_only=True)
quantize_fp4 = dot.quantizer(FP4_QUAD, "packed_byte")
fp6_indices = dot.quantizer(FP6_LUT, "packed_byte")


class VPU:
    """VpuMath.scala rounds a * 1 ± b and a * b once, preserving subnormals."""

    format = BF16
    bf16 = fmt.BF16Lanes(format="bf16", rounding="nearest_even", nan=0x7FC0)
    scalar = ScalarArithmetic(format, bf16.rounding, ("add", "multiply"))

    # One result per BF16 input. MX zeros exp(x ≤ −128) and flushes reciprocal underflow.
    tables = fmt.BF16_LUT.references(
        format="bf16", sign_insensitive=("rsqrt",),
        exp="bef18c66d85d243adcc00e195886204f658a09641e9ead73bfa1bf87eea2caa8",
        reciprocal="3afcfb6444f4cfb1294539129d5e7f33028e83d74b41e39be2daff552ddd3bb3",
        rsqrt="7badbc5277c26e3ef3329c52dbfcfd35000ef98bdeb69ceba98a3da7b3873db4",
    )

    elementwise: ClassVar[dict[str, Record]] = dict(
        add=bf16.add(),
        subtract=bf16.subtract(),
        multiply=bf16.multiply(),
        maximum=bf16.maximum,
        row_max=bf16.row_max,
        row_sum=bf16.tree_sum(FP32),
        **tables,
    )

    # Pair adjacent lanes in FP32. Fold physical rows in order and round at group end.
    exp_sub = LaneSequence("subtract", then="exp")
    ops = direct_lanes(
        elementwise, **scalar.lanes,
        row_abs_max=LaneSequence("row_max", magnitude=True),
        exp_sub=exp_sub, exp_sum=replace(exp_sub, secondary="row_sum"),
    )


v, flag = formulas.Symbols(), formulas.Symbols(flags=True)


def direct_fp6(fmt: Formula, lut: Formula) -> Formula:
    return (fmt == MX_FP6) & ~lut


def packed(fmt: Formula, alternate: Formula, lut: Formula) -> Formula:
    """Direct FP6 occupies a byte. An FP6 table index occupies a nibble."""
    return ((fmt != MX_FP8) | alternate) & ~direct_fp6(fmt, lut)


def table_bits(fmt: Formula, lut: Formula) -> Formula:
    return select((fmt == MX_FP6) & lut, FP6.bits, FP8.bits)


def output_pitch(*, full: Formula, bf16: Formula, packed: Formula) -> Formula:
    """Full accumulator readout overrides the configured output format."""
    return select(v.full_c, full, select(v.bf16, bf16, packed))


class Packing:
    """Packing equations shared by host readout, matrix products and convolution."""

    primary_fp8 = (v.out_format == MX_FP8) & ~flag.alt
    direct = direct_fp6(v.out_format, flag.uselut)
    separate = flag.bf16 | primary_fp8 | direct
    # A live codebook can turn FP8 output into sub-byte indices.
    byte_codes = direct | all_of(v.out_format == MX_FP8, ~flag.alt, formulas.UNKNOWN)

    @staticmethod
    def formats(mode: Fields) -> Equations:
        """Decode the retained format bits. The weight path can invert the alternate flag."""
        return Equations(
            fmt_a=mode.a_format, fmt_w=mode.b_format, alt=mode.alt_format, uselut=mode.lut,
            alt_w=mode.alt_format ^ mode.weight_alt_xor, out_format=mode.out_format,
            act_quad=packed(v.fmt_a, flag.alt, flag.uselut),
            weight_quad=packed(v.fmt_w, flag.alt_w, flag.uselut),
            bf16=v.out_format == FULL_PRECISION, beat=(1 + v.bf16) * v.sw.mesh_dim * v.bytes.bf16,
        )

    # Pairs occupy one iteration. A lookup table forces a packed index.
    pairing = Equations(
        narrow_act=flag.act_quad | (v.A_lut != 0),
        narrow_type=flag.weight_quad | (v.B_lut != 0),
        shared=~flag.narrow_act & ~flag.narrow_type,
        ipair=~flag.narrow_act, pair=~flag.narrow_type,
    )

    lookups = (
        ("activation codebooks", v.A_lut, v.act_books, v.lut_bits_a),
        ("weight codebooks", v.B_lut, v.weight_books, v.lut_bits_b),
    )
    tables_valid = (
        implies(v.A_lut != 0, flag.uselut & (v.fmt_a == MX_FP6)),
        implies(v.B_lut != 0, flag.uselut & (v.fmt_w == MX_FP6)),
    )
    no_tables = v.A_lut == 0, v.B_lut == 0, ~flag.uselut
    dim = v.DIM
    # MxGeom.W column groups occupy one physical accumulator row.
    fold = config.Accumulator.width(dim, v.sw.scale_block) // dim
    bf16_rows_per_tile = dim * v.bytes.bf16 * (1 + v.narrow_act) * (1 + v.narrow_type)

    # One accumulator row holds a quad or four singles. The 16-lane store
    # groups four single-width column tiles into two complete chunks.
    accumulator_rows = select(v.narrow_type, dim, dim // config.Accumulator.entry.elements)
    singles = (v.fmt_w == MX_FP8) & (v.I % v.T == 0) & (v.J % 4 == 0)
    full_groups = all_of(
        dim == 16, v.fmt_a == v.fmt_w, ~flag.alt, ~flag.alt_w,
        ~flag.uselut, v.A_lut == 0, v.B_lut == 0, ~flag.reuse_tiled, ~flag.layernorm,
        (v.fmt_w == MX_FP4) | singles,
    )

    # Byte offsets for advancing one output tile along I or J.
    row = dim * v.C_stride
    pitches = Equations(
        quad_nd=select(v.pair, v.J, 2 * v.J),
        C_row_tile=output_pitch(full=2 * row, bf16=4 * row, packed=v.quad_nd * dim),
        C_col_tile=output_pitch(full=dim * dim // 2, bf16=4 * dim, packed=dim // 8),
        tag_paired=(flag.weight_quad & ~flag.act_quad) | flag.shared,
        tag_split=flag.act_quad | flag.weight_quad | flag.shared,
        P=(1 + v.tag_paired) * v.S,
    )

    store = Equations(byte_codes=byte_codes, tsplit=flag.reuse_tiled & flag.stores_spad & flag.ipair & flag.byte_codes)
    mirror = primary_fp8 & ~flag.uselut

    @classmethod
    def tables(cls, groups: Formula) -> Equations:
        """Activation codebooks span K. Weight codebooks can repeat for each complete block."""
        activation_rows = (v.I * cls.dim) << v.narrow_act
        weight_columns = (v.J * cls.dim) << v.narrow_type
        books = formulas.maximum(weight_columns >> v.G, 1)
        repeats = select(v.lut_per_k_block, groups, 1)
        return Equations(
            lut_bits_a=table_bits(v.fmt_a, flag.uselut), lut_bits_b=table_bits(v.fmt_w, flag.uselut),
            act_books=activation_rows >> v.G,
            weight_books=books * repeats,
        )

    @staticmethod
    def scale_walk(base: Formula, rows: Formula, columns: Formula) -> Equations:
        """Cover both scale layouts. Zero rows with live columns wrap the write counter."""
        i, j, lanes = v.scale_tiles_i, v.scale_tiles_j, v.sw.mesh_dim
        groups = j * (1 + v.weight_quad) * lanes // v.sw.scale_block
        grouped = groups * v.walk_rows * 2 * lanes
        packed = j // 2 * i * lanes
        wraps = (i == 0) & (j != 0)
        return Equations(
            scale_base=base, scale_tiles_i=rows, scale_tiles_j=columns,
            walk_rows=select(v.act_quad, i, formulas.ceil_div(i, 2)),
            walk_bytes=select(wraps, formulas.UNKNOWN, formulas.maximum(grouped, packed)),
        )


def numerics(dim: int = CONFIG.dim, projection: PackedFormat = SELECTED) -> Numerics:
    return dot.contract(
        config.IMAGE.namespace, dim, projection, vector=VPU.format, zero_seed=(dot.direct,), elementwise=VPU.elementwise,
        raw_readout=RAW,
        lane_bits=BF16.bits, extra_formats={"reference": FP32, "packed_byte": unsigned(8), "scale_byte": unsigned(8)},
        unresolved=(
            "Lane-storage bits are a 16-bit container, not a uniform floating-point arithmetic format.",
            "FP4/FP6 packing, scale application and BF16 rounding need independent numerical qualification.",
        ),
    )
