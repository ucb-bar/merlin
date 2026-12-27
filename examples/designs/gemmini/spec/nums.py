"""Signed mesh arithmetic. Port annotations are signed bit widths."""

from merlin.contracts.numerics.elementwise import MAX_POOL, SUM
from merlin.contracts.numerics.integer import (
    Readout, SerialDot, equation, saturate, scale_binary32, shift_even, signed_reduction,
)
from merlin.contracts.numerics.quantizer import SymmetricQuantization

OPERAND_BITS, PARTIAL_SUM_BITS, ACCUMULATOR_BITS = 8, 20, 32

# q = clamp(round_even(x / scale), lo, hi). Activations use the full signed
# range. Weights omit the unpaired minimum. First choice in each list is the default.
QUANTIZATION = SymmetricQuantization(
    activation_observers=("histogram", "minmax"),
    weight_observer="minmax",
    weight_groups=("readout", "channel"),
)


class GemminiNumerics(SerialDot):
    """A MAC wraps at 20 bits. The accumulator adds signed 32-bit partial results."""

    @equation
    def mac(a: OPERAND_BITS, b: OPERAND_BITS, previous: PARTIAL_SUM_BITS) -> PARTIAL_SUM_BITS:
        return previous + a * b

    @equation
    def accumulator_add(lhs: ACCUMULATOR_BITS, rhs: ACCUMULATOR_BITS) -> ACCUMULATOR_BITS:
        return lhs + rhs

    @equation
    def full_readout(accumulator: ACCUMULATOR_BITS) -> ACCUMULATOR_BITS:
        return accumulator

    @staticmethod
    def shifted_cell_output(value, shift, propagate, previous_propagate):
        if propagate != previous_propagate:
            value = shift_even(value, shift)
        return saturate(value, PARTIAL_SUM_BITS)

    @staticmethod
    def narrow_readout(accumulator, scale_bits, relu):
        """Apply ReLU, multiply in binary32, round ties to even and clip to INT8."""
        value = max(0, accumulator) if relu else accumulator
        return scale_binary32(value, scale_bits, OPERAND_BITS)

    @staticmethod
    def valid_scale(bits):
        return 0 < bits < 0x7F800000  # Positive, finite binary32.


def numerics(target):
    return signed_reduction(
        target=target,
        name="raw_i8",
        quantization=QUANTIZATION,
        mac=GemminiNumerics.mac,
        add=GemminiNumerics.accumulator_add,
        readout=GemminiNumerics.full_readout,
        shift_when="propagate selector changes",
        exits=dict(
            raw=Readout.RAW,
            scaled=Readout.SCALED_F32,
            shift_rne=Readout.SHIFT_EVEN,
            requant_half_up=Readout.SHIFT_HALF_UP,
        ),
        elementwise=dict(byte_sum=SUM, byte_pool=MAX_POOL),
        unresolved=("Integer-shift and half-up software requantization require separate path bindings.",),
    )
