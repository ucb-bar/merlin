"""Signed mesh arithmetic. Each cast marks a wrap boundary."""

from merlin.contracts.numerics.arithmetic import signed_bounds
from merlin.contracts.numerics.elementwise import MAX_POOL, SUM
from merlin.contracts.numerics.integer import (
    Int,
    Readout,
    SerialDot,
    equation,
    saturate,
    scale_binary32,
    shift_even,
    signed_reduction,
)
from merlin.contracts.numerics.quantizer import SymmetricQuantization
from merlin.contracts.views import Numerics

IDENTITY_SCALE = 0x3F800000  # Binary32.

Element     = Int(8)
Partial     = Int(20)
Accumulator = Int(32)

OPERAND_RANGE, ACCUMULATOR_RANGE = signed_bounds(Element.bits), signed_bounds(Accumulator.bits)


class GemminiMath(SerialDot):
    """The mesh wraps each MAC. The accumulator adds sign-extended partial sums."""

    @equation(Element, Element, Partial)
    def mac(a: int, b: int, previous: int) -> int:
        return Partial(previous + a * b)

    @staticmethod
    def shifted_cell_output(value: int, shift: int, propagate: bool, previous_propagate: bool) -> int:
        """Only a change of the propagate selector shifts a departing partial sum."""
        departing = propagate != previous_propagate
        shifted = shift_even(value, shift) if departing else value
        return saturate(shifted, Partial.bits)

    @equation(Accumulator, Accumulator)
    def accumulator_add(lhs: int, rhs: int) -> int:
        return Accumulator(lhs + rhs)

    @equation(Accumulator)
    def full_readout(accumulator: int) -> int:
        return Accumulator(accumulator)

    @staticmethod
    def narrow_readout(accumulator: int, scale_bits: int, relu: bool) -> int:
        """Apply ReLU, multiply in binary32, round ties to even and clip to INT8."""
        activated = max(0, accumulator) if relu else accumulator
        return scale_binary32(activated, scale_bits, Element.bits)

    @staticmethod
    def valid_scale(bits: int) -> bool:
        return 0 < bits < 0x7F800000  # Positive, finite binary32.


# Each exit selects a rounding policy for the accumulated result.
MATRIX = "raw_i8"
EXITS = {
    "raw": Readout.RAW,
    "scaled": Readout.SCALED_F32,
    "shift_rne": Readout.SHIFT_EVEN,
    "requant_half_up": Readout.SHIFT_HALF_UP,
    "wrapped": Readout.WRAPPED,
    "rectified": Readout.RECTIFIED,
}
LANES = {"byte_sum": SUM, "byte_pool": MAX_POOL}

# q = clamp(round_even(x / scale), lo, hi). Activations use the full signed
# range. Weights omit the unpaired minimum. First choice in each list is the default.
QUANTIZATION = SymmetricQuantization(
    activation_observers=("histogram", "minmax"),
    weight_groups=("readout", "channel"),
)


def numerics(target: str | None = None) -> Numerics:
    if target is None:
        from .config import TARGET
        target = TARGET
    return signed_reduction(
        target=target, name=MATRIX, quantization=QUANTIZATION,
        mac=GemminiMath.mac,
        add=GemminiMath.accumulator_add,
        readout=GemminiMath.full_readout,
        shift_when="propagate selector changes",
        exits=EXITS,
        elementwise=LANES,
        unresolved=("Integer-shift and half-up software requantization require separate path bindings.",),
    )
