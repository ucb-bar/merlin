"""Gemmini’s signed mesh arithmetic and accumulator readout."""

from dataclasses import dataclass

from lib.numerics.bits import round_shift_even
from lib.numerics.integer_readout import positive_finite_scale, raw_readout, scaled_readout
from spec import Body, Bool, SInt, UInt, functional, s

Operand, PartialSum, Accumulator = SInt(8), SInt(20), SInt(32)
PE_BITS, ACC_BITS = PartialSum.width, Accumulator.width


@dataclass(frozen=True)
class GemminiNumerics:
    dot: Body

    @functional
    def mac(a: Operand, b: Operand, previous: PartialSum) -> PartialSum:
        return s(PE_BITS, previous + a * b)

    @classmethod
    def for_mesh(cls, lanes):
        Row = Operand[lanes]
        mac = cls.mac

        @functional
        def mesh_dot(a: Row, b: Row, seed: Operand) -> Accumulator:
            total = seed
            for k in range(lanes):
                total = mac(a[k], b[k], total)
            return total

        return cls(mesh_dot)

    @functional
    def shifted_cell_output(value: Accumulator, shift: UInt(5),
                            propagate: Bool, previous_propagate: Bool) -> PartialSum:
        if propagate != previous_propagate:
            magnitude = round_shift_even(abs(value), shift)
            value = -magnitude if value < 0 else magnitude
        limit = 1 << (PE_BITS - 1)
        return min(limit - 1, max(-limit, value))

    @functional
    def accumulator_add(lhs: Accumulator, rhs: Accumulator) -> Accumulator:
        return s(ACC_BITS, lhs + rhs)

    full_readout = staticmethod(raw_readout)
    narrow_readout = staticmethod(scaled_readout)
    valid_scale = staticmethod(positive_finite_scale)
