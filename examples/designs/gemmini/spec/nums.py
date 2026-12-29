"""Signed mesh arithmetic. Port annotations are signed bit widths."""

from typing import Annotated

from merlin.contracts.numerics.elementwise import MAX_POOL, SUM
from merlin.contracts.numerics.integer import (
    Readout, SerialDot, equation, saturate, scale_binary32, shift_even, signed_reduction,
)
from merlin.contracts.numerics.quantizer import SymmetricQuantization
from merlin.contracts.views import Numerics

MATRIX = "raw_i8"
LANES = dict(byte_sum=SUM, byte_pool=MAX_POOL)
OPERAND_BITS, PARTIAL_SUM_BITS, ACCUMULATOR_BITS = 8, 20, 32

# q = clamp(round_even(x / scale), lo, hi). Activations use the full signed
# range. Weights omit the unpaired minimum. First choice in each list is the default.
QUANTIZATION = SymmetricQuantization(
    activation_observers=("histogram", "minmax"),
    weight_observer="minmax",
    weight_groups=("readout", "channel"),
)


Element = Annotated[int, OPERAND_BITS]
Partial = Annotated[int, PARTIAL_SUM_BITS]
Accumulator = Annotated[int, ACCUMULATOR_BITS]


class GemminiNumerics(SerialDot):
    """A MAC wraps at 20 bits. The accumulator adds signed 32-bit partial results."""

    @staticmethod
    @equation
    def mac(a: Element, b: Element, previous: Partial) -> Partial:
        return previous + a * b

    @staticmethod
    @equation
    def accumulator_add(lhs: Accumulator, rhs: Accumulator) -> Accumulator:
        return lhs + rhs

    @staticmethod
    @equation
    def full_readout(accumulator: Accumulator) -> Accumulator:
        return accumulator

    @staticmethod
    def shifted_cell_output(value: int, shift: int, propagate: bool, previous_propagate: bool) -> int:
        if propagate != previous_propagate:
            value = shift_even(value, shift)
        return saturate(value, PARTIAL_SUM_BITS)

    @staticmethod
    def narrow_readout(accumulator: int, scale_bits: int, relu: bool) -> int:
        """Apply ReLU, multiply in binary32, round ties to even and clip to INT8."""
        value = max(0, accumulator) if relu else accumulator
        return scale_binary32(value, scale_bits, OPERAND_BITS)

    @staticmethod
    def valid_scale(bits: int) -> bool:
        return 0 < bits < 0x7F800000  # Positive, finite binary32.


def numerics(target: str | None = None) -> Numerics:
    if target is None:
        from .config import TARGET
        target = TARGET
    return signed_reduction(
        target=target,
        name=MATRIX,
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
            wrapped=Readout.WRAPPED,
            rectified=Readout.RECTIFIED,
        ),
        elementwise=LANES,
        unresolved=("Integer-shift and half-up software requantization require separate path bindings.",),
    )
