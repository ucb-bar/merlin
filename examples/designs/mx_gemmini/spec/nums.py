"""MX operand assignments, per-lane reduction precision and quality criteria."""

from dataclasses import asdict, dataclass, replace

from merlin.contracts import unsigned
from merlin.contracts.formulas import UNKNOWN, Formula, Symbols, all_of, any_of, ceil_div, maximum, negate
from merlin.contracts.isa.equations import Equations
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.blocks import BlockScale, PackedFormat, PackedLayout
from merlin.contracts.numerics.declarations import BinaryFloat, Codebook, ScalarArithmetic, external_reduction
from merlin.contracts.views import Numerics, Record

from .config import CONFIG, PROJECTION, SCALE_BLOCK
from .isa_encoding import MX_FP4, MX_FP6, MX_FP8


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
PROJECTIONS = (FP8_SINGLE, FP6_LUT, FP4_QUAD)
PRODUCT_FORMAT = E4M3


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

    # Pairs occupy one iteration. A lookup table forces a packed index.
    pairing = Equations(
        narrow_act=any_of(v.act_quad, v.A_lut != 0), narrow_type=any_of(v.weight_quad, v.B_lut != 0),
        shared=all_of(negate(v.narrow_act), negate(v.narrow_type)),
        ipair=negate(v.narrow_act), pair=negate(v.narrow_type),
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


def lane_precision(dim: int) -> tuple[tuple[int, int], ...]:
    """(Exponent bits, fraction bits) in reduction order for the profiled meshes."""
    if dim in (4, 8):
        return ((8, 7),) * dim
    if dim in (16, 32):
        return ((4, 4),) * 8 + ((4, 5),) * 2 + ((4, 6),) * 5 + ((8, 7),) * (dim - 15)
    raise ValueError("no lane precision profile for this mesh")


def select_projection(name: str) -> PackedFormat:
    for profile in PROJECTIONS:
        if name == profile.name:
            return profile
    raise ValueError(f"unknown projection profile {name!r}")


FORMATS = {
    "operand": E4M3.record(),
    "fp6": E3M2.record(), "fp4": E2M1.record(),
    "bf16": BF16.record(), "reference": FP32.record(),
    # Storage words do not imply integer arithmetic for the packed operands.
    "packed_byte": unsigned(8), "scale_byte": unsigned(8),
    "lane_storage": unsigned(16),
}

PACKED_BLOCK = "The block-scaled recurrence is evaluated by the typed tile reference."
QUALITY_METRIC = "token-weighted perplexity ratio against the same reference evaluation"


def block(operand: str, engine: str, reason: str, **arithmetic: object) -> Record:
    """All three reductions restore the paired scale and accumulate tiles in BF16."""
    policy = dict(
        model=dict(engine=engine, version=1),
        scale_domain="paired_exponent_in_normal_range",
        output_domain="normal_or_zero_bf16",
        **arithmetic,
    )
    return external_reduction(
        operand=operand, partial_sum="lane_storage", accumulator="bf16", result="bf16",
        unsupported=reason, policy=policy,
    )


def packed_block(name: str, operand: str, projection: PackedFormat, product: str) -> Record:
    return block(
        operand, "mx_packed_block_reference", PACKED_BLOCK,
        format=name, execute_format=projection.config_code,
        codebook_bytes_per_pair=projection.codebook_bytes, product=product,
        **({"tile_codebook": projection.tile.record()} if projection.tile else {}),
        layout="codes_then_e8m0_then_codebook",
        activation_pairs=projection.packing.activation, weight_pairs=projection.packing.weight,
    )


FP8_PRODUCT = "mx_fp8"
FP4_PRODUCT = "mx_fp4"
LUT_PRODUCT = "mx_fp6_lut"

REDUCTIONS = {
    FP8_PRODUCT: block(
        "operand", "mx_fp8_block_reference",
        "MX block-scaled arithmetic uses the selected packed block contract. "
        "The scalar integer reference does not evaluate it.",
        activation="e4m3_codes_with_final_e8m0_column", weight="e4m3_codes_with_final_e8m0_row",
        result="bf16", product="truncate_to_3_fraction_bits_flush_below_2pow_minus16_saturate_at_448",
        input_domain="finite_e4m3_codes_and_finite_e8m0_scales",
    ),
    FP4_PRODUCT: packed_block("fp4", "fp4", FP4_QUAD, "truncate_to_3_fraction_bits"),
    LUT_PRODUCT: packed_block("fp6_lut", "fp6", FP6_LUT, "truncate_to_3_fraction_bits_saturate_at_448"),
}


def numerical_spec(dim: int, projection: PackedFormat) -> Record:
    if projection not in PROJECTIONS or dim not in projection.decoder_meshes:
        raise ValueError("decoder projection format and mesh have no upstream workload profile")
    return {
        "selected_projection": projection.name,
        "projection_formats": [profile.record() for profile in PROJECTIONS],
        "scale_block": SCALE_BLOCK,
        "operand_scale": E8M0_SCALE.record("E8M0"),
        "input_scale_direction": "divide",
        "output_scale_direction": "multiply",
        "product": "truncate to three fraction bits, flush below 2^-16 and saturate at magnitude 448",
        "lane_precision_by_mesh": {str(mesh): [list(lane) for lane in lane_precision(mesh)]
                                   for mesh in (4, 8, 16, 32)},
        "reduction": "round the incoming sum and the product to lane precision (nearest even), add them, and "
                     "round the sum to lane precision (nearest even)",
        "tile_accumulation": "scale tile sum, round to BF16, accumulate tiles in BF16",
        "fp4_rounding": "Round BF16 to E3M1 ties-to-even, then pack to saturating E2M1",
        "fp6_lut_assignment": "Normalized input to E3M2, nearest entry in the codebook, "
                              "ties to the lowest original index",
        "attention_format": FP8_SINGLE.name,
        "kv_cache_format": FP8_SINGLE.name,
        "vpu_format": BF16.name,
        "moe_expert_formats": [FP8_SINGLE.name, FP4_QUAD.name],
        "moe_router_format": FP8_SINGLE.name,
        "moe_fp4_weight_scale": asdict(replace(E8M0_SCALE, exponent_shift=2)),
        "mixed_k_mask": f"One bit per {SCALE_BLOCK} K values; zero selects plain E4M3 or direct FP6, "
                        "one selects the primary format.",
        "scale_codec_requirement": "Alternate codecs require mx_flex_scales.",
        "kernel_comparison": "exact BF16 bits against the selected independent kernel golden",
        "screening": ["relative_frobenius_error", "cosine_similarity"],
        "quality_metric": QUALITY_METRIC,
        "quality_bound": {"unresolved": "Supply checkpoint, corpus, token policy and perplexity-ratio "
                                        "acceptance bound."},
        "host_packing": projection.packing.equations(),
        "optional_scale_codecs": ["E8M0", "E8M0_RNE", *(f"E{x}M{8 - x}_unsigned_relative_base" for x in range(2, 8))],
    }


SELECTED = select_projection(PROJECTION)


def numerics(dim: int = CONFIG.dim, projection: PackedFormat = SELECTED) -> Numerics:
    return numerical_contract(
        "mx_gemmini",
        formats=FORMATS,
        functions={},
        reductions=REDUCTIONS,
        policy=numerical_spec(dim, projection),
        unresolved=(
            "Lane-storage bits are a 16-bit container, not a uniform floating-point arithmetic format.",
            "FP4/FP6 packing, scale application, BF16 rounding and whole-model quality need "
            "independent numerical qualification.",
        ),
    )
