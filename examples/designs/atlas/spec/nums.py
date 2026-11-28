"""Selected FP8/BF16 matrix precision, without a floating-point reference engine."""

from merlin.contracts import floating

FORMATS = {"operand": floating("fp8.e4m3.raw", 8), "partial_sum": floating("bf16.raw", 16),
           "accumulator": floating("bf16.raw", 16), "result": floating("bf16.raw", 16)}

POLICY = {'model': {'engine': 'finite_binary_reference'},
 'operand_dtype': 'fp8_e4m3',
 'accumulator_dtype': 'bf16',
 'readout_dtype': 'bf16',
 'subnormal_operand_flush': True,
 'internal_arithmetic': {'operand_domain': {'exponent_range': [1, 14], 'signed_zero': True},
                         'addend_domain': 'finite_normal_or_zero',
                         'output_overflow': 'finite_bf16_clamp'},
 'product_rounding': 'accumulator_format',
 'rounding': 'rne',
 'reduction_order': 'index_sequential',
 'reduction_cadence': 'per_step',
 'input_domain': {'nonfinite': 'forbid'},
 'output_domain': {'nonfinite': 'forbid'}}

NUMERICS = {
    "schema": "merlin.design.nums.v1", "target": "atlas", "formats": FORMATS, "functions": {},
    "reductions": {'fp8_bf16_systolic': {'operand': 'operand', 'partial_sum': 'partial_sum', 'accumulator': 'accumulator', 'result': 'result', 'mac': None, 'add': None, 'readout': None, 'unsupported': 'FP8/BF16 matrix arithmetic is not implemented by the public integer reference.'}},
    "policy": POLICY,
    "unresolved": ["Anchored MXU1 arithmetic, vector numerics and application quality limits are not migrated."],
}
