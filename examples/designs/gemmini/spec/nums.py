"""Integer matrix precision, readout scaling and numerical acceptance."""

from lib.blocks.integer_readout import (
    mesh_readout_equations, positive_finite_scale, raw_readout, replaces_accumulator,
    scaled_readout, shared_grid_residual_relu, signed_mesh_arithmetic, stationary_weight, unit_scale_readout,
)
from spec import Unresolved, Bool, FP32_FORMAT, SInt, UInt, cdfg, functional, numerical_model
from spec.core.captured_values import CapturedFunction
from spec.intent.workloads import OutputEvaluation
from spec.intent.programming import ValueOperation
from spec.intent.numerics import Calibration, NumericalStudy, Precision, Quantization, ReductionPolicy, NumericalContract, ReadoutArithmetic
from spec.intent.indexed import IndexedReduction

from .config import MESH_DIM


# region 1. Integer formats

Operand = SInt(8)
PartialSum = SInt(20)
Accumulator = SInt(32)
MAC_BITS = PartialSum.width


# endregion

# region 2. Indexed dot and accumulator arithmetic


OperandRow = Operand[MESH_DIM]
NarrowRow = OperandRow
WideRow = Accumulator[MESH_DIM]


internal_mac, mesh_dot, shifted_cell_output, accumulator_add = signed_mesh_arithmetic(
    Operand, PartialSum, Accumulator, MESH_DIM,
)


ACCUMULATE = ValueOperation("accumulate", accumulator_add)
OUTPUT_QUALITY = OutputEvaluation(
    Unresolved("maximum_absolute_error", "Supply an allowed absolute error at the workload output.")
)

@functional
def accumulate_tile(activation: OperandRow, weight: OperandRow, previous: Accumulator) -> Accumulator:
    return accumulator_add(previous, mesh_dot(activation, weight, 0))


WEIGHT_STATIONARY = ReductionPolicy("weight_stationary", mesh_dot, PartialSum, "wrap_each_mac", internal_mac, (0,), accumulate_tile)
STUDY = NumericalStudy(
    reference=Precision(Operand, Operand, Accumulator, Accumulator),
    realizations=(WEIGHT_STATIONARY,),
    candidate_weights=(Operand, SInt(4)),
    candidate_activations=(SInt(4),),
    evaluation=OUTPUT_QUALITY,
    calibration=Calibration.unspecified(),
    quantization=(Quantization(scaled_readout, FP32_FORMAT.dtype, "multiply"),),
)


@functional
def dot_step(lhs: Operand, rhs: Operand, total: Accumulator) -> Accumulator:
    return total + lhs * rhs


# The logical dot returns i32. The mesh binding supplies the narrower
# internal MAC width for the compiler's range proof.
RAW_DOT = IndexedReduction(
    inputs=(("row", "inner"), ("inner", "column")),
    output=("row", "column"),
    reduce=("inner",),
    seed=0,
    step=dot_step,
)


# endregion

# region 3. Arithmetic policy


# The contraction output path gives the rounding at each configured readout stage.
NUMERICS = NumericalContract(
    engine="integer_reference",
    operand_dtype="int8",
    accumulator_dtype="i32",
    readout_dtype="i32",
    subnormal_operand_flush=False,
    overflow="wrap_internal_mac",
    internal_arithmetic={
        "signed_operand_bits": Operand.width,
        "mac_result_bits": MAC_BITS,
        "mac_result_overflow": f"wrap_to_{MAC_BITS}_bits",
        "full_operation_overflow_policy": "bounded_exact_requires_each_partial_sum",
    },
    readout=ReadoutArithmetic(
        acc_scale_rounding="half_even",
        narrowing="saturate_to_declared_dtype",
        requant_rounding="half_up",
        hardware_integer_shift_rounding="rne",
        shift="operation_parameter",
    ),
)
# endregion


GemminiNumerics = numerical_model(
    "GemminiNumerics", study=STUDY, accumulate=ACCUMULATE,
    operand=Operand, partial_sum=PartialSum, accumulator=Accumulator, scale=FP32_FORMAT,
    mac=internal_mac, mesh_dot=mesh_dot, accumulator_add=accumulator_add,
    raw_readout=raw_readout, scaled_readout=scaled_readout, policy=NUMERICS,
)

# region 4. Mesh readout and accumulation

dot, accumulator_result = mesh_readout_equations(OperandRow, mesh_dot, accumulator_add)

COMPUTE_VALUES = (
    CapturedFunction("gemmini.execute.stationary_weight", stationary_weight),
    CapturedFunction("gemmini.execute.dot_with_seed", mesh_dot),
    CapturedFunction("gemmini.execute.accumulator_result", accumulator_result),
)

# endregion
