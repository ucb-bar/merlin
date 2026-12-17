"""MX operand assignments, per-lane reduction precision and quality criteria."""

from dataclasses import dataclass
from math import frexp, isfinite, ldexp, sqrt

from lib.numerics.bf16_exp_q12 import exponential_bf16
from lib.numerics.bf16_lut import sqrt_q16
from lib.numerics.bf16_vector import maximum
from lib.numerics.bits import highest_set_bit
from lib.numerics.e4m3 import E8M0, E8M0_FORMAT
from lib.numerics.mx_rounding import e2m1, finite_code_value, floating_encoder, poisoned_code, scale_bf16
from spec import BF16, Bool, E4M3_FORMAT, FP32_FORMAT, FloatFormat, Type, UInt, Unresolved, functional, numerical_model

from .app import Applications
from .isa_encoding import FormatSelector, MX_FP4, MX_FP6, MX_FP8


# region 1. Block formats and workload assignments

@dataclass(frozen=True)
class ProjectionFormat:
    name: str
    operand: Type
    config_code: int
    elements_per_byte: int
    decoder_meshes: tuple[int, ...]
    codebook_entries: int = 0
    codebook_log2_rows: int = 0
    alternate: FloatFormat | None = None

    @property
    def encoding(self):
        for encoding in (E4M3_FORMAT, E3M2, E2M1):
            if self.operand == encoding.dtype:
                return encoding
        raise ValueError(f"no encoder for {self.operand.name}")

    def storage_offset(self, role, row, column, row_pitch_bytes):
        """Byte offset and low-bit position in the packed host matrix."""
        if min(row, column) < 0 or row_pitch_bytes < 1 or role not in ("activation", "weight"):
            raise ValueError("expected nonnegative matrix coordinates and a positive host pitch")
        packing = self.elements_per_byte
        if role == "activation":
            row, lane = divmod(row, packing)
        else:
            column, lane = divmod(column, packing)
        if column >= row_pitch_bytes:
            raise ValueError("column outside the host row")
        return row * row_pitch_bytes + column, lane * (8 // packing)

    @property
    def codebook_bytes(self):
        return self.codebook_entries * self.operand.bits // 8


E5M2 = FloatFormat(Type("e5m2", 8), sign_bits=1, exponent_bits=5, fraction_bits=2, bias=15)
E3M2 = FloatFormat(Type("e3m2", 6), sign_bits=1, exponent_bits=3, fraction_bits=2, bias=3)
E2M3 = FloatFormat(Type("e2m3", 6), sign_bits=1, exponent_bits=2, fraction_bits=3, bias=1)
E2M1 = FloatFormat(Type("e2m1", 4), sign_bits=1, exponent_bits=2, fraction_bits=1, bias=1)

FP8_SINGLE = ProjectionFormat("fp8", E4M3_FORMAT.dtype, MX_FP8, 1, (8, 16, 32), alternate=E5M2)
FP6_LUT = ProjectionFormat("fp6", E3M2.dtype, MX_FP6, 2, (4, 8, 16), codebook_entries=16,
                           codebook_log2_rows=4, alternate=E2M3)
FP4_QUAD = ProjectionFormat("fp4", E2M1.dtype, MX_FP4, 2, (4, 8, 16))
PROJECTIONS = (FP8_SINGLE, FP6_LUT, FP4_QUAD)
PRODUCT_FORMAT = E4M3_FORMAT
SCALE_BLOCK = 32

@dataclass(frozen=True)
class BlockScale:
    """Shared scale for one block along the operand's contraction dimension."""
    elements: int = SCALE_BLOCK
    bias: int = E8M0_FORMAT.bias
    minimum_absmax: float = 2.0**-23
    nonfinite_code: int = (1 << E8M0_FORMAT.exponent_bits) - 1
    exponent_shift: int = 0

    def encode(self, values):
        if len(values) != self.elements:
            raise ValueError(f"expected {self.elements} decoded operand values")
        if any(not isfinite(x) for x in values):
            return self.nonfinite_code
        peak = max(self.minimum_absmax, max(map(abs, values)))
        exponent = frexp(peak)[1] - 1 - self.exponent_shift
        return min(self.nonfinite_code - 1, max(0, exponent + self.bias))

    def decode_finite(self, code):
        if type(code) is not int or not 0 <= code < self.nonfinite_code:
            raise ValueError("expected a finite E8M0 scale")
        return ldexp(1.0, code - self.bias)


E8M0_SCALE = BlockScale()


# endregion

# region 2. Selected requantization semantics

e4m3 = floating_encoder(FP8_SINGLE.encoding)
e5m2 = floating_encoder(FP8_SINGLE.alternate)
e3m2 = floating_encoder(FP6_LUT.encoding)
e2m3 = floating_encoder(FP6_LUT.alternate)


CodebookCode = FP6_LUT.operand
CODEBOOK_ENTRIES = FP6_LUT.codebook_entries
Codebook = CodebookCode[CODEBOOK_ENTRIES]
CodebookIndex = UInt((FP6_LUT.codebook_entries - 1).bit_length())
codebook_value = finite_code_value(FP6_LUT.encoding)


@functional
def nearest_codebook_entry(value: CodebookCode, table: Codebook) -> CodebookIndex:
    """Minimize absolute error, preserving the first index on a tie."""
    target = codebook_value(value)
    best = 0
    distance = abs(target - codebook_value(table[0]))
    for index in range(1, CODEBOOK_ENTRIES):
        candidate = abs(target - codebook_value(table[index]))
        if candidate < distance:
            best = index
            distance = candidate
    return best


@functional
def quantize_lane(value: BF16, scale: E8M0, format_code: FormatSelector,
                  alternate: Bool, block_nan: Bool, block_inf: Bool) -> UInt(8):
    if block_nan or block_inf:
        return poisoned_code(value, block_nan)
    scaled = scale_bf16(value, scale)
    if format_code == MX_FP8:
        return e5m2(scaled) if alternate else e4m3(scaled)
    if format_code == MX_FP6:
        return e2m3(scaled) if alternate else e3m2(scaled)
    # Full-precision result beats bypass these lanes in the requantizer.
    return e2m1(scaled)


# endregion

# MX BF16 vector variants from SpecIR 6b3ad220.

# VpuMath.scala implements ADDS as a*1+b and MULS as a*b with HardFloat
# rounding once to BF16. These are strict operations, including subnormals.
SCALAR_VPU_ARITHMETIC = {
    "format": BF16,
    "rounding": "nearest_even",
    "operations": ("add", "multiply"),
}
RCP_TABLE = tuple(round(65536 / (1 + i / 128)) for i in range(128))
lut_square_root = sqrt_q16(round(65536 * sqrt(1 + i / 128)) for i in range(128))


@functional
def clamped_exp(value: BF16) -> BF16:
    if value & 0x8000 and 0x4300 <= (value & 0x7FFF) < 0x7F80:
        return 0
    return exponential_bf16(value, False)


@functional
def reciprocal_flush_underflow(value: BF16) -> BF16:
    sign = value & 0x8000
    exponent = (value >> 7) & 255
    if exponent == 255:
        return sign
    if exponent == 0:
        return sign | 0x7F80
    fixed = RCP_TABLE[value & 127]
    highest = highest_set_bit(fixed, 17)
    adjusted = 254 + highest - 16 - exponent
    if adjusted <= 0:
        return sign
    if adjusted >= 255:
        return sign | 0x7F80
    return sign | (adjusted << 7) | ((fixed >> (highest - 7)) & 127)


@functional
def reciprocal_square_root_flush_underflow(value: BF16) -> BF16:
    return reciprocal_flush_underflow(lut_square_root(value))


# region 3. Numerical realization and evaluation

def lane_precision(dim):
    """(Exponent bits, fraction bits) in reduction order for the profiled meshes."""
    if dim in (4, 8):
        return ((8, 7),) * dim
    if dim in (16, 32):
        return ((4, 4),) * 8 + ((4, 5),) * 2 + ((4, 6),) * 5 + ((8, 7),) * (dim - 15)
    raise ValueError("no lane precision profile for this mesh")


def select_projection(name):
    for profile in PROJECTIONS:
        if name == profile.name:
            return profile
    raise ValueError(f"unknown projection profile {name!r}")


def numerical_spec(dim, projection, applications=Applications):
    if projection not in PROJECTIONS or dim not in projection.decoder_meshes:
        raise ValueError("decoder projection format and mesh have no upstream workload profile")
    return numerical_model(
        "MxNumerics", applications=applications, reference=FP32_FORMAT.dtype,
        fp6_weight_calibration=f"E3M2 codebook fit per {1 << FP6_LUT.codebook_log2_rows} columns, up to 50 iterations",
        fp6_activation_calibration=f"One fitted E3M2 codebook per tensor, replicated per {1 << FP6_LUT.codebook_log2_rows} rows",
        projection_choices=PROJECTIONS, projection=projection, attention=FP8_SINGLE, kv_cache=FP8_SINGLE,
        moe_expert_choices=(FP8_SINGLE, FP4_QUAD), moe_router=FP8_SINGLE, vpu=BF16,
        vpu_lane_equations={"exp": clamped_exp, "rcp": reciprocal_flush_underflow,
                            "rsqrt": reciprocal_square_root_flush_underflow, "max": maximum},
        moe_fp4_weight_scale=BlockScale(exponent_shift=2), moe_fp4_activation_scale=E8M0_SCALE,
        operand_scale=E8M0_SCALE, requantize=quantize_lane, nearest_codebook_entry=nearest_codebook_entry,
        input_scale_direction="divide", output_scale_direction="multiply",
        fp4_rounding="Round BF16 to E3M1 ties-to-even, then pack to saturating E2M1",
        fp6_lut_assignment="BF16 normalized input to E3M2, nearest entry in the row-group codebook, ties to the lowest original index",
        optional_scale_codecs=("E8M0", "E8M0_RNE", *(f"E{x}M{8-x}_unsigned_relative_base" for x in range(2, 8))),
        scale_codec_requirement="Alternate codecs require mx_flex_scales.",
        mixed_k_mask=f"One bit per {SCALE_BLOCK} K values; zero selects plain E4M3 or direct FP6, one selects the primary format.",
        product="truncate to three fraction bits, flush below 2^-16 and saturate at magnitude 448",
        lane_precision=lane_precision(dim),
        reduction="round both inputs to lane precision (nearest even), then add exactly",
        tile_accumulation="scale tile sum, round to BF16, accumulate tiles in BF16",
        kernel_comparison="exact BF16 bits against the selected independent kernel golden",
        screening=("relative_frobenius_error", "cosine_similarity"),
        quality_metric="token-weighted perplexity ratio against the same reference evaluation",
        quality_bound=Unresolved("perplexity_ratio", "Supply the checkpoint, corpus, token policy and acceptance bound."),
    )


Numerics = numerical_spec(16, FP8_SINGLE)

# endregion
