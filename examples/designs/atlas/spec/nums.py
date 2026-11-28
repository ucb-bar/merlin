"""Matrix precision choices, FP8 scaling and requirements at the application output."""


from lib.blocks.anchor_alignment import (
    anchored_row_equations, aligned_previous, aligned_product, convert_aligned_integer, partial_sum_exponent, product_exponent,
)
from lib.blocks.bf16_accumulation import mxu0_mac, product_add_bf16, systolic_row_equations
from lib.blocks.bits import I32, U8, U32, U64, highest_set_bit, round_shift_even, sign_extend, signed32, wrap32
from lib.blocks.recoded_float import add_bf16, subtract_bf16
from lib.blocks.e4m3 import (
    accumulator_row_conversions, exact_fp8_pack_operand, reciprocal_e8m0_scales, mxu0_mac_input_domain,
    dequantize, pack_accumulator, quantize, scale_exponent, unpack_accumulator, widen_bf16,
    E8M0, E8M0_FORMAT, FP8Product, PRODUCT_FORMAT, ScaleExponent, decode_e4m3, encode_e4m3, fp8_product,
)
from spec import (
    Unresolved, BF16, BF16_FORMAT, Bool, E4M3_FORMAT, FP8, FP32_FORMAT, SInt, UInt, cdfg, functional, numerical_model, spatial,
)
from spec.core.captured_values import CapturedFunction
from spec.intent.workloads import OutputEvaluation
from spec.intent.programming import ValueOperation
from spec.intent.numerics import Calibration, NumericalStudy, Precision, Quantization, ReductionPolicy, NumericalContract, ReductionArithmetic

from .config import TILE


# region 1. Formats and encodings

U16 = UInt(16)
Fp8Row = FP8[TILE]
Fp8Tile = FP8[TILE, TILE]
Bf16Row = BF16[TILE]


push_accumulator_fp8, pop_accumulator_fp8 = accumulator_row_conversions(TILE)


# endregion


# region 2. Matrix accumulation

systolic_dot, systolic_accumulator_lane, systolic_row = systolic_row_equations(TILE, TILE)

ANCHOR_OPERANDS = TILE + 1  # Products and the incoming BF16 partial sum.
Products = FP8Product[TILE]


(add_anchor_headroom, anchor_exponent, finish_anchor,
 mxu1_anchor_dot, inner_product_row) = anchored_row_equations(TILE, TILE)

# endregion


VPU_QUANTIZATION = Quantization(quantize, E8M0, "divide", "clamp_to_max_finite", scale_exponent)
QUANTIZE_ACTIVATION = ValueOperation("quantize_activation", quantize, VPU_QUANTIZATION)
DECODE_SCALE = ValueOperation("decode_scale", scale_exponent)
OUTPUT_QUALITY = OutputEvaluation(Unresolved(
    "maximum_absolute_error", "Supply an allowed absolute error at the workload output.",
))

@functional
def anchored_accumulate(activation: Fp8Row, weight: Fp8Row, previous: BF16) -> BF16:
    return mxu1_anchor_dot(activation, weight, previous, True)


SYSTOLIC = ReductionPolicy("systolic", systolic_accumulator_lane, BF16, "per_mac", fp8_product, (0, False), systolic_dot)
ANCHORED = ReductionPolicy("anchored", mxu1_anchor_dot, I32, "aligned_sum_then_bf16", aligned_product, (0, False), anchored_accumulate)
STUDY = NumericalStudy(
    reference=Precision.uniform(FP32_FORMAT.dtype),
    realizations=(SYSTOLIC, ANCHORED),
    candidate_weights=(FP8, SInt(8), SInt(4)),
    candidate_activations=(SInt(8), SInt(4)),
    evaluation=OUTPUT_QUALITY,
    calibration=Calibration.unspecified(),
    quantization=(
        VPU_QUANTIZATION,
        Quantization(pack_accumulator, E8M0, "multiply", "allow_rounded_reserved"),
    ),
)


# region 3. FP8 admission and compiler numerics

# The direct projection's operands pack losslessly only on the admitted domain.
# MXU0 rounds each partial sum before the next term consumes it.

EXACT_FP8_PACK_OPERAND = "atlas.fp8.exact_pack_operand"
RECIPROCAL_E8M0_SCALES = "atlas.fp8.reciprocal_scales"


FP8_ADMISSION_VALUES = (
    CapturedFunction(EXACT_FP8_PACK_OPERAND, exact_fp8_pack_operand),
    CapturedFunction(RECIPROCAL_E8M0_SCALES, reciprocal_e8m0_scales),
)

FINITE_DOMAIN = {"nonfinite": "forbid"}

NUMERICS = NumericalContract(
    engine="finite_binary_reference",
    operand_dtype="fp8_e4m3",
    accumulator_dtype="bf16",
    readout_dtype="bf16",
    subnormal_operand_flush=True,
    reduction=ReductionArithmetic(
        product_rounding="accumulator_format",
        rounding="rne",
        order="index_sequential",
        cadence="per_step",
    ),
    input_domain=FINITE_DOMAIN,
    output_domain=FINITE_DOMAIN,
    internal_arithmetic={
        "operand_domain": {"exponent_range": [1, 14], "signed_zero": True},
        "addend_domain": "finite_normal_or_zero",
        "output_overflow": "finite_bf16_clamp",
    },
)
COMPILER_NUMERICS = NUMERICS.record()


# endregion


AtlasNumerics = numerical_model(
    "AtlasNumerics", study=STUDY, decode_scale=DECODE_SCALE,
    formats=(E4M3_FORMAT, BF16_FORMAT, FP32_FORMAT, E8M0_FORMAT, PRODUCT_FORMAT),
    scale=scale_exponent, vpu_pack=quantize, mxu_pop=pack_accumulator, widen_bf16=widen_bf16,
    vpu_unpack=dequantize, mxu_seed=unpack_accumulator,
    systolic_dot=systolic_dot, anchored_dot=mxu1_anchor_dot,
    bf16_add=add_bf16, bf16_subtract=subtract_bf16,
    systolic_reference_domain=NUMERICS,
)
