"""MX operand assignments, per-lane reduction precision and quality criteria."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import frexp, isfinite, ldexp

from merlin.contracts import unsigned
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.declarations import BinaryFloat, Codebook, ScalarArithmetic, external_reduction
from merlin.contracts.views import Numerics, Record

from .config import CONFIG, PROJECTION, SCALE_BLOCK
from .isa_encoding import MX_FP4, MX_FP6, MX_FP8


@dataclass(frozen=True)
class ProjectionFormat:
    name: str
    operand: BinaryFloat
    config_code: int
    elements_per_byte: int
    decoder_meshes: tuple[int, ...]
    native: Codebook | None = None
    tile: Codebook | None = None
    alternate: BinaryFloat | None = None

    def __post_init__(self) -> None:
        if bool(self.native) != bool(self.tile):
            raise ValueError("indexed operands require both native and tile layouts")
        for layout in (self.native, self.tile):
            if layout and (layout.entry_bits != self.operand.bits or layout.entries != 1 << (8 // self.elements_per_byte)):
                raise ValueError("codebook disagrees with the operand or index width")

    def storage_offset(self, role: str, row: int, column: int, row_pitch_bytes: int) -> tuple[int, int]:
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
    def codebook_bytes(self) -> int:
        return self.tile.table_bytes if self.tile else 0

    @property
    def codebook_entries(self) -> int:
        return self.tile.entries if self.tile else 0

    def record(self) -> Record:
        row = {
            "name": self.name, "operand": {"name": self.operand.name, "bits": self.operand.bits},
            "config_code": self.config_code, "elements_per_byte": self.elements_per_byte,
            "decoder_meshes": list(self.decoder_meshes), "codebook_entries": self.codebook_entries,
            "codebook_bytes": self.codebook_bytes,
            "stored_bits_per_element": 8 // self.elements_per_byte,
        }
        if self.native:
            row["native_codebook"] = self.native.record()
        if self.alternate is not None:
            row["alternate_operand"] = {"name": self.alternate.name, "bits": self.alternate.bits,
                                        "bias": self.alternate.bias,
                                        # No multiplier, codebook finder or byte path of the selected build takes it.
                                        "availability": "disabled"}
        row["payload_kind"] = "codebook_index" if self.codebook_entries else "encoded_float"
        return row


E4M3 = BinaryFloat("fp8.e4m3.raw", exponent_bits=4, fraction_bits=3, bias=7)
E5M2 = BinaryFloat("e5m2", exponent_bits=5, fraction_bits=2, bias=15)
E3M2 = BinaryFloat("e3m2", exponent_bits=3, fraction_bits=2, bias=3)
E2M3 = BinaryFloat("e2m3", exponent_bits=2, fraction_bits=3, bias=1)
E2M1 = BinaryFloat("e2m1", exponent_bits=2, fraction_bits=1, bias=1)
BF16 = BinaryFloat("bf16.raw", exponent_bits=8, fraction_bits=7, bias=127)
FP32 = BinaryFloat("fp32.raw", exponent_bits=8, fraction_bits=23, bias=127)
E8M0_BIAS, E8M0_EXPONENT_BITS = 127, 8

FP8_SINGLE = ProjectionFormat("fp8", E4M3, MX_FP8, 1, (8, 16, 32), alternate=E5M2)
FP6_LUT = ProjectionFormat(
    "fp6", E3M2, MX_FP6, 2, (4, 8, 16), alternate=E2M3,
    native=Codebook(16, E3M2.bits, group_size=16, activation_fit="tensor", weight_fit="group", max_iterations=50),
    tile=Codebook(16, E3M2.bits, group_size=2, activation_fit="group", weight_fit="group", max_iterations=50),
)
FP4_QUAD = ProjectionFormat("fp4", E2M1, MX_FP4, 2, (4, 8, 16))
PROJECTIONS = (FP8_SINGLE, FP6_LUT, FP4_QUAD)
PRODUCT_FORMAT = E4M3


@dataclass(frozen=True)
class BlockScale:
    """Shared scale for one block along the operand's contraction dimension."""
    elements: int = SCALE_BLOCK
    bias: int = E8M0_BIAS
    minimum_absmax: float = 2.0**-23
    nonfinite_code: int = (1 << E8M0_EXPONENT_BITS) - 1
    exponent_shift: int = 0

    def encode(self, values: Sequence[float]) -> int:
        if len(values) != self.elements:
            raise ValueError(f"expected {self.elements} decoded operand values")
        if any(not isfinite(x) for x in values):
            return self.nonfinite_code
        peak = max(self.minimum_absmax, max(map(abs, values)))
        exponent = frexp(peak)[1] - 1 - self.exponent_shift
        return min(self.nonfinite_code - 1, max(0, exponent + self.bias))

    def decode_finite(self, code: int) -> float:
        if type(code) is not int or not 0 <= code < self.nonfinite_code:
            raise ValueError("expected a finite E8M0 scale")
        return ldexp(1.0, code - self.bias)


E8M0_SCALE = BlockScale()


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


def select_projection(name: str) -> ProjectionFormat:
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


def packed_block(name: str, operand: str, projection: ProjectionFormat, product: str) -> Record:
    return block(
        operand, "mx_packed_block_reference", PACKED_BLOCK,
        format=name, execute_format=projection.config_code,
        codebook_bytes_per_pair=projection.codebook_bytes, product=product,
        **({"tile_codebook": projection.tile.record()} if projection.tile else {}),
        layout="codes_then_e8m0_then_codebook", activation_pairs="rows", weight_pairs="columns",
    )


REDUCTIONS = dict(
    mx_fp8=block(
        "operand", "mx_fp8_block_reference",
        "MX block-scaled arithmetic uses the selected packed block contract. "
        "The scalar integer reference does not evaluate it.",
        activation="e4m3_codes_with_final_e8m0_column", weight="e4m3_codes_with_final_e8m0_row",
        result="bf16", product="truncate_to_3_fraction_bits_flush_below_2pow_minus16_saturate_at_448",
        input_domain="finite_e4m3_codes_and_finite_e8m0_scales",
    ),
    mx_fp4=packed_block("fp4", "fp4", FP4_QUAD, "truncate_to_3_fraction_bits"),
    mx_fp6_lut=packed_block("fp6_lut", "fp6", FP6_LUT, "truncate_to_3_fraction_bits_saturate_at_448"),
)


def numerical_spec(dim: int, projection: ProjectionFormat) -> Record:
    if projection not in PROJECTIONS or dim not in projection.decoder_meshes:
        raise ValueError("decoder projection format and mesh have no upstream workload profile")
    return {
        "selected_projection": projection.name,
        "projection_formats": [profile.record() for profile in PROJECTIONS],
        "scale_block": SCALE_BLOCK,
        "operand_scale": {
            "codec": "E8M0", **asdict(E8M0_SCALE),
            "encode": "floor(log2(max(minimum_absmax, max(abs(values))))) - exponent_shift + bias, "
                      "clamped to [0,254]; nonfinite inputs use 255",
            "decode": "2**(code - bias), for codes 0 through 254",
        },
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
        "moe_fp4_weight_scale": asdict(BlockScale(exponent_shift=2)),
        "mixed_k_mask": f"One bit per {SCALE_BLOCK} K values; zero selects plain E4M3 or direct FP6, "
                        "one selects the primary format.",
        "scale_codec_requirement": "Alternate codecs require mx_flex_scales.",
        "kernel_comparison": "exact BF16 bits against the selected independent kernel golden",
        "screening": ["relative_frobenius_error", "cosine_similarity"],
        "quality_metric": QUALITY_METRIC,
        "quality_bound": {"unresolved": "Supply checkpoint, corpus, token policy and perplexity-ratio "
                                        "acceptance bound."},
        "host_packing": {
            "activation_byte_offset": "(row // elements_per_byte) * row_pitch_bytes + column",
            "activation_bit_offset": "(row % elements_per_byte) * (8 // elements_per_byte)",
            "weight_byte_offset": "row * row_pitch_bytes + column // elements_per_byte",
            "weight_bit_offset": "(column % elements_per_byte) * (8 // elements_per_byte)",
        },
        "optional_scale_codecs": ["E8M0", "E8M0_RNE", *(f"E{x}M{8 - x}_unsigned_relative_base" for x in range(2, 8))],
    }


SELECTED = select_projection(PROJECTION)


def numerics(dim: int = CONFIG.dim, projection: ProjectionFormat = SELECTED) -> Numerics:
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
