"""Gemmini's signed mesh arithmetic and accumulator readout."""

from dataclasses import dataclass

from merlin.contracts import evaluate_scalar, scalar, signed

OPERAND_BITS, PARTIAL_SUM_BITS, ACCUMULATOR_BITS = 8, 20, 32


def _round_shift_even(value, shift):
    if shift == 0:
        return value
    kept, remainder = divmod(value, 1 << shift)
    midpoint = 1 << (shift - 1)
    return kept + int(remainder > midpoint or (remainder == midpoint and kept % 2))


@dataclass(frozen=True)
class GemminiNumerics:
    lanes: int

    @classmethod
    def for_mesh(cls, lanes):
        return cls(lanes)

    MAC = scalar("mac", [("a", OPERAND_BITS, True), ("b", OPERAND_BITS, True),
                         ("previous", PARTIAL_SUM_BITS, True)],
                 [PARTIAL_SUM_BITS, True], "previous + a * b")
    ADD = scalar("add", [("lhs", ACCUMULATOR_BITS, True), ("rhs", ACCUMULATOR_BITS, True)],
                 [ACCUMULATOR_BITS, True], "lhs + rhs")
    READOUT = scalar("readout", [("accumulator", ACCUMULATOR_BITS, True)],
                     [ACCUMULATOR_BITS, True], "accumulator")

    @classmethod
    def mac(cls, a, b, previous):
        return evaluate_scalar(cls.MAC, a, b, previous)

    @classmethod
    def accumulator_add(cls, lhs, rhs):
        return evaluate_scalar(cls.ADD, lhs, rhs)

    @classmethod
    def full_readout(cls, accumulator):
        return evaluate_scalar(cls.READOUT, accumulator)

    def dot(self, a, b, seed):
        if len(a) != self.lanes or len(b) != self.lanes:
            raise ValueError("both operands must span the mesh")
        for lhs, rhs in zip(a, b):
            seed = self.mac(lhs, rhs, seed)
        return seed

    @staticmethod
    def shifted_cell_output(value, shift, propagate, previous_propagate):
        if propagate != previous_propagate:
            magnitude = _round_shift_even(abs(value), shift)
            value = -magnitude if value < 0 else magnitude
        limit = 1 << (PARTIAL_SUM_BITS - 1)
        return min(limit - 1, max(-limit, value))

    @staticmethod
    def narrow_readout(accumulator, scale_bits, relu):
        """Apply binary32 scaling, round to nearest even, and clip to INT8."""
        value = 0 if relu and accumulator < 0 else accumulator
        exponent = (scale_bits >> 23) & 255
        fraction = scale_bits & 0x7fffff
        negative = (value < 0) != (scale_bits >> 31 != 0)
        if exponent == 255:
            if fraction or value == 0:
                return 127
            return -128 if negative else 127
        if value == 0 or (exponent == 0 and fraction == 0):
            return 0
        magnitude = abs(value)
        integer_shift = max(0, magnitude.bit_length() - 24)
        integer_sig = _round_shift_even(magnitude, integer_shift)
        scale_sig = fraction + (0x800000 if exponent else 0)
        product = integer_sig * scale_sig
        product_shift = max(0, product.bit_length() - 24)
        product_sig = _round_shift_even(product, product_shift)
        power = integer_shift + max(exponent, 1) - 150 + product_shift
        if power >= 7:
            return -128 if negative else 127
        rounded = product_sig << power if power >= 0 else _round_shift_even(product_sig, -power)
        return max(-128, min(-rounded if negative else rounded, 127))

    @staticmethod
    def valid_scale(bits):
        return 0 < bits < 0x7F800000


def numerics():
    math = GemminiNumerics
    return {
        "schema": "merlin.design.nums", "target": "gemmini",
        "formats": {
            "operand": signed(OPERAND_BITS), "partial_sum": signed(PARTIAL_SUM_BITS),
            "accumulator": signed(ACCUMULATOR_BITS), "result": signed(ACCUMULATOR_BITS),
        },
        "functions": {"mac": math.MAC, "add": math.ADD, "readout": math.READOUT},
        "reductions": {"raw_i8": {"operand": "operand", "partial_sum": "partial_sum",
                                 "accumulator": "accumulator", "result": "result",
                                 "mac": "mac", "add": "add", "readout": "readout", "unsupported": None}},
        "elementwise": {"byte_sum": {"format": "operand", "rounding": "exact", "operations": ["saturating_sum"]},
                        "byte_pool": {"format": "operand", "rounding": "exact", "operations": ["max_pool"]}},
        "policy": {
            "model": {"engine": "integer_reference"}, "operand_dtype": "int8",
            "accumulator_dtype": "i32", "readout_dtype": "i32", "subnormal_operand_flush": False,
            "internal_arithmetic": {
                "signed_operand_bits": OPERAND_BITS, "mac_result_bits": PARTIAL_SUM_BITS,
                "mac_result_overflow": f"wrap_to_{PARTIAL_SUM_BITS}_bits",
                "full_operation_overflow_policy": "bounded_exact_requires_each_partial_sum",
            },
            "readout": {
                "acc_scale_rounding": "half_even", "narrowing": "saturate_to_declared_dtype",
                "requant_rounding": "half_up", "hardware_integer_shift_rounding": "rne",
                "output_stationary": {"shift_when": "propagate selector changes",
                                      "saturate_to_signed_bits": PARTIAL_SUM_BITS},
                "shift": "operation_parameter",
            },
            "overflow": "wrap_internal_mac",
        },
        "readouts": {
            "shift_rne": {"input": "accumulator", "output": "operand", "steps": ["right_shift_rne", "saturate"]},
            "requant_half_up": {"input": "accumulator", "output": "operand",
                               "steps": ["right_shift_half_up", "saturate"]},
            "raw": {"input": "accumulator", "output": "result", "steps": []},
            "scaled": {"input": "accumulator", "output": "operand",
                       "steps": ["convert_f32_rne", "multiply_f32_rne", "round_even", "saturate"]},
        },
        "regression": {"integer": "exact", "default_layer_atol": 0, "default_layer_rtol": 0,
                       "default_quality_regression": 0},
        "unresolved": ["Integer-shift and half-up software requantization require separate path bindings."],
    }
