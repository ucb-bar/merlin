"""MX operand assignments, per-lane reduction precision and quality criteria."""

from dataclasses import asdict, dataclass
from math import frexp, isfinite, ldexp

from merlin.contracts import unsigned
from merlin.contracts.numerics import data_format as encoding

from .config import SCALE_BLOCK
from .isa_encoding import MX_FP4, MX_FP6, MX_FP8


# region 1. Block formats and workload assignments

@dataclass(frozen=True)
class FloatFormat:
    name: str
    bits: int
    exponent_bits: int
    fraction_bits: int
    bias: int


@dataclass(frozen=True)
class ProjectionFormat:
    name: str
    operand: FloatFormat
    config_code: int
    elements_per_byte: int
    decoder_meshes: tuple[int, ...]
    codebook_entries: int = 0
    codebook_log2_rows: int = 0
    alternate: FloatFormat | None = None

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

    def record(self):
        row = {
            "name": self.name, "operand": {"name": self.operand.name, "bits": self.operand.bits},
            "config_code": self.config_code, "elements_per_byte": self.elements_per_byte,
            "decoder_meshes": list(self.decoder_meshes), "codebook_entries": self.codebook_entries,
            "codebook_log2_rows": self.codebook_log2_rows, "codebook_bytes": self.codebook_bytes,
            "stored_bits_per_element": 8 // self.elements_per_byte,
        }
        if self.alternate is not None:
            row["alternate_operand"] = {"name": self.alternate.name, "bits": self.alternate.bits,
                                        "bias": self.alternate.bias,
                                        # No multiplier, codebook finder or byte path of the selected build takes it.
                                        "availability": "disabled"}
        row["payload_kind"] = "codebook_index" if self.codebook_entries else "encoded_float"
        return row


E4M3 = FloatFormat("fp8.e4m3.raw", 8, exponent_bits=4, fraction_bits=3, bias=7)
E5M2 = FloatFormat("e5m2", 8, exponent_bits=5, fraction_bits=2, bias=15)
E3M2 = FloatFormat("e3m2", 6, exponent_bits=3, fraction_bits=2, bias=3)
E2M3 = FloatFormat("e2m3", 6, exponent_bits=2, fraction_bits=3, bias=1)
E2M1 = FloatFormat("e2m1", 4, exponent_bits=2, fraction_bits=1, bias=1)
BF16 = FloatFormat("bf16.raw", 16, exponent_bits=8, fraction_bits=7, bias=127)
FP32 = FloatFormat("fp32.raw", 32, exponent_bits=8, fraction_bits=23, bias=127)
E8M0_BIAS, E8M0_EXPONENT_BITS = 127, 8

FP8_SINGLE = ProjectionFormat("mxfp8", E4M3, MX_FP8, 1, (8, 16, 32), alternate=E5M2)
FP6_LUT = ProjectionFormat("mxfp6_lut", E3M2, MX_FP6, 2, (4, 8, 16), codebook_entries=16,
                           codebook_log2_rows=4, alternate=E2M3)
FP4_QUAD = ProjectionFormat("mxfp4", E2M1, MX_FP4, 2, (4, 8, 16))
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


# The requantizer puts the largest element of a block between 1 and 2, for every format, so that the products of data it
# converted stay in range (MxRequantizer.scala). No command changes that. app.py picks the rule for what software converts.
E8M0_SCALE = BlockScale()
SCALE_RULES = {"requantizer": {"mode": "floor", "max_exp": E8M0_SCALE.exponent_shift,
                               "smallest_peak": E8M0_SCALE.minimum_absmax}}


# endregion

# region 2. BF16 vector arithmetic

# VpuMath.scala implements ADDS as a*1+b and MULS as a*b with HardFloat
# rounding once to BF16. These are strict operations, including subnormals.
SCALAR_VPU_ARITHMETIC = {
    "format": BF16,
    "rounding": "nearest_even",
    "operations": ("add", "multiply"),
}

# How far a result of the vector unit may be from the exact one. This is a current heuristic, to be refined later. exp,
# reciprocal and rsqrt come from tables. On Spike they are off by at most two steps of BF16, which is 1.6 %. expsub and
# expsum round a - b to BF16 first, and the exponential magnifies that error, so they stay this close only for small
# numbers. The absolute part is the smallest normal number.
VECTOR_TOLERANCE = {"relative": 0.02, "absolute": 2.0**-126}

# endregion

# region 3. Numerical realization and evaluation

def lane_precision(dim):
    """(Exponent bits, fraction bits) in reduction order for the profiled meshes."""
    if dim in (4, 8):
        return ((8, 7),) * dim
    if dim in (16, 32):
        return ((4, 4),) * 8 + ((4, 5),) * 2 + ((4, 6),) * 5 + ((8, 7),) * (dim - 15)
    raise ValueError("no lane precision profile for this mesh")


def select_projection(name, dim):
    profile = next((profile for profile in PROJECTIONS if profile.name == name), None)
    if profile is None or dim not in profile.decoder_meshes:
        offered = ", ".join(row.name for row in PROJECTIONS if dim in row.decoder_meshes)
        raise ValueError(f"no {name!r} projection profile for a {dim}-lane mesh; the default format is one of {offered}")
    return profile


# "block" runs along the contraction, where 32 elements share a scale. "group" runs along the other index, where 16 rows
# or columns share a codebook.
CODEBOOK = encoding.Codebook(4, {"block": None, "group": 1 << FP6_LUT.codebook_log2_rows})
MX_FORMATS = {
    E4M3: encoding.microscaling("mxfp8", encoding.E4M3, axis="block", block=SCALE_BLOCK),
    E3M2: encoding.microscaling("mxfp6", encoding.E3M2, axis="block", block=SCALE_BLOCK),
    E2M1: encoding.microscaling("mxfp4", encoding.E2M1, axis="block", block=SCALE_BLOCK),
}
FORMATS = {
    **{fmt.name: fmt.record(element.name) for element, fmt in MX_FORMATS.items()},
    "mxfp6_lut": encoding.microscaling("mxfp6_lut", encoding.E3M2, axis="block", block=SCALE_BLOCK,
                                       codebook=CODEBOOK).record(E3M2.name),
    "e3m2": encoding.DataFormat("e3m2", encoding.E3M2).record(E3M2.name),
    "e8m0": encoding.DataFormat("e8m0", encoding.E8M0).record(),
    "bf16": encoding.DataFormat("bf16", encoding.BF16).record(BF16.name),
    "fp32": encoding.DataFormat("fp32", encoding.F32).record(FP32.name),
    # Storage words do not imply integer arithmetic for the packed operands.
    "packed_byte": unsigned(8), "scale_byte": unsigned(8),
    "lane_storage": unsigned(16),
}

PACKED_BLOCK = "The block-scaled recurrence is evaluated by the typed tile reference."
QUALITY_METRIC = "token-weighted perplexity ratio against the same reference evaluation"


def packed_block(name, projection, product):
    return {
        "operand": projection.name, "partial_sum": "lane_storage", "accumulator": "bf16", "result": "bf16",
        "mac": None, "add": None, "readout": None, "unsupported": PACKED_BLOCK,
        "policy": {
            "model": {"engine": "mx_packed_block_reference", "version": 1},
            "format": name, "execute_format": projection.config_code,
            "codebook_bytes_per_pair": projection.codebook_bytes, "product": product,
            "layout": "codes_then_e8m0_then_codebook",
            "activation_pairs": "rows", "weight_pairs": "columns",
            "scale_domain": "paired_exponent_in_normal_range", "output_domain": "normal_or_zero_bf16",
        },
    }


MX_FP8 = {
    "operand": "mxfp8", "partial_sum": "lane_storage", "accumulator": "bf16", "result": "bf16",
    "mac": None, "add": None, "readout": None,
    "unsupported": "MX block-scaled arithmetic uses the selected packed block contract. "
                   "The scalar integer reference does not evaluate it.",
    "policy": {"model": {"engine": "mx_fp8_block_reference", "version": 1},
               "activation": "e4m3_codes_with_final_e8m0_column",
               "weight": "e4m3_codes_with_final_e8m0_row", "result": "bf16",
               "product": "truncate_to_3_fraction_bits_flush_below_2pow_minus16_saturate_at_448",
               "input_domain": "finite_e4m3_codes_and_finite_e8m0_scales",
               "scale_domain": "paired_exponent_in_normal_range", "output_domain": "normal_or_zero_bf16"},
}
REDUCTIONS = {
    "mx_fp8": MX_FP8,
    "mx_fp8_unscaled": {**MX_FP8, "policy": {**MX_FP8["policy"], "activation": "e4m3_codes", "weight": "e4m3_codes",
                                             "input_domain": "finite_e4m3_codes", "scale_domain": "every_scale_is_one"}},
    "mx_fp4": packed_block("fp4", FP4_QUAD, "truncate_to_3_fraction_bits"),
    "mx_fp6_lut": packed_block("fp6_lut", FP6_LUT, "truncate_to_3_fraction_bits_saturate_at_448"),
}


def products(dim):
    """How the mesh multiplies and adds. A product is truncated to ``fraction_bits``. One below ``flush_below`` becomes
    zero, and one at or above ``limit`` becomes ``limit``. ``sums`` has the type of the partial sum after each product of
    one tile, as (exponent bits, fraction bits). With four exponent bits a sum ends at 248 to 254."""
    return {"mesh": {"fraction_bits": PRODUCT_FORMAT.fraction_bits, "rounding": "toward_zero", "flush_below": 2.0**-16,
                     "limit": 448.0, "sums": [list(lane) for lane in lane_precision(dim)], "overflow": "infinity",
                     "total": "bf16"}}


# What a conversion from BF16 does besides one rounding to the nearest element: an FP4 element is rounded to E3M1 first and
# has no negative zero, and one with a codebook is rounded to E3M2 before the nearest entry is searched.
CONVERSIONS = {"mxfp4": {"rounded_first_to": [3, 1], "negative_zero": False}, "mxfp6_lut": {"rounded_first_to": [3, 2]}}


def numerical_spec():
    group = 1 << FP6_LUT.codebook_log2_rows
    return {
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
        "lane_precision_by_mesh": {str(mesh): [list(lane) for lane in lane_precision(mesh)]
                                   for mesh in (4, 8, 16, 32)},
        "reduction": "round the incoming sum and the product to lane precision (nearest even), add them, and "
                     "round the sum to lane precision (nearest even)",
        "tile_accumulation": "scale tile sum, round to BF16, accumulate tiles in BF16",
        "fp4_rounding": "Round BF16 to E3M1 ties-to-even, then pack to saturating E2M1",
        "fp6_lut_assignment": "BF16 normalized input to E3M2, nearest entry in the row-group codebook, "
                              "ties to the lowest original index",
        "fp6_weight_calibration": f"E3M2 codebook fit per {group} columns, up to 50 iterations",
        "fp6_activation_calibration": f"One fitted E3M2 codebook per tensor, replicated per {group} rows",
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
            "codebook_grouping": f"FP6 activation codebooks group {group} rows; weight codebooks "
                                 f"group {group} columns.",
        },
        "optional_scale_codecs": ["E8M0", "E8M0_RNE", *(f"E{x}M{8 - x}_unsigned_relative_base" for x in range(2, 8))],
    }


def numerics(dim):
    return {
        "schema": "merlin.design.nums", "target": "mx_gemmini",
        "formats": FORMATS, "functions": {}, "reductions": REDUCTIONS,
        "tolerances": {"vector": VECTOR_TOLERANCE}, "products": products(dim), "scale_rules": SCALE_RULES,
        "conversions": CONVERSIONS,
        "policy": numerical_spec(),
        "unresolved": ["Lane-storage bits are a 16-bit container, not a uniform floating-point arithmetic format.",
                       "The FP4 expert-weight policy pairs FP4 weights with FP8 activations. No processing element "
                       "multiplies that pair, so it is evaluated on the host only.",
                       "FP4/FP6 packing, scale application, BF16 rounding and whole-model quality need "
                       "independent numerical qualification."],
    }

# endregion
