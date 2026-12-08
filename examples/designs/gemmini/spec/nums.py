"""Signed integer matrix arithmetic and the selected hardware readout policy."""

from merlin.contracts import scalar, signed

OPERAND_BITS = 8
PARTIAL_SUM_BITS = 20
ACCUMULATOR_BITS = 32
FORMATS = {
    "operand": signed(OPERAND_BITS),
    "partial_sum": signed(PARTIAL_SUM_BITS),
    "accumulator": signed(ACCUMULATOR_BITS),
    "result": signed(ACCUMULATOR_BITS),
}
MAC = scalar(
    "mac", [("lhs", OPERAND_BITS, True), ("rhs", OPERAND_BITS, True),
            ("partial", PARTIAL_SUM_BITS, True)],
    [PARTIAL_SUM_BITS, True], "((partial + lhs * rhs + sign) & mask) - sign",
    constants={"sign": 1 << (PARTIAL_SUM_BITS - 1), "mask": (1 << PARTIAL_SUM_BITS) - 1},
)
ADD = scalar(
    "add", [("previous", ACCUMULATOR_BITS, True), ("partial", ACCUMULATOR_BITS, True)],
    [ACCUMULATOR_BITS, True], "previous + partial",
)
READOUT = scalar("readout", [("value", ACCUMULATOR_BITS, True)], [ACCUMULATOR_BITS, True], "value")

POLICY = {'model': {'engine': 'integer_reference'},
 'operand_dtype': 'int8',
 'accumulator_dtype': 'i32',
 'readout_dtype': 'i32',
 'subnormal_operand_flush': False,
 'internal_arithmetic': {'signed_operand_bits': OPERAND_BITS,
                         'mac_result_bits': PARTIAL_SUM_BITS,
                         'mac_result_overflow': 'wrap_to_20_bits',
                         'full_operation_overflow_policy': 'bounded_exact_requires_each_partial_sum'},
 'readout': {'acc_scale_rounding': 'half_even',
             'narrowing': 'saturate_to_declared_dtype',
             'requant_rounding': 'half_up',
             'hardware_integer_shift_rounding': 'rne',
             'output_stationary': {
                 'shift_when': 'propagate selector changes',
                 'saturate_to_signed_bits': PARTIAL_SUM_BITS,
             },
             'shift': 'operation_parameter'},
 'overflow': 'wrap_internal_mac'}

NUMERICS = {
    "schema": "merlin.design.nums", "target": "gemmini",
    "formats": FORMATS, "functions": {"mac": MAC, "add": ADD, "readout": READOUT},
    "reductions": {'raw_i8': {'operand': 'operand', 'partial_sum': 'partial_sum', 'accumulator': 'accumulator', 'result': 'result', 'mac': 'mac', 'add': 'add', 'readout': 'readout', 'unsupported': None}},
    "policy": POLICY,
    "readouts": {
        "shift_rne": {"input": "accumulator", "output": "operand", "steps": ["right_shift_rne", "saturate"]},
        "requant_half_up": {"input": "accumulator", "output": "operand", "steps": ["right_shift_half_up", "saturate"]},
        "raw": {"input": "accumulator", "output": "result", "steps": []},
        "scaled": {"input": "accumulator", "output": "operand",
                   "steps": ["convert_f32_rne", "multiply_f32_rne", "round_even", "saturate"]},
    },
    "regression": {"integer": "exact", "default_layer_atol": 0, "default_layer_rtol": 0,
                   "default_quality_regression": 0},
    "unresolved": ["Integer-shift and half-up software requantization require separate path bindings."],
}
