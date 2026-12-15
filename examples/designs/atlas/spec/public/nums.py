"""Selected FP8/BF16 matrix precision and Atlas compiler conversion rules."""

from merlin.contracts import floating
from .config import TILE

FORMATS = {"operand": floating("fp8.e4m3.raw", 8), "partial_sum": floating("bf16.raw", 16),
           "accumulator": floating("bf16.raw", 16), "result": floating("bf16.raw", 16)}

POLICY = {'model': {'engine': 'finite_binary_reference'},
 'operand_dtype': 'fp8_e4m3',
 'accumulator_dtype': 'bf16',
 'readout_dtype': 'bf16',
 'subnormal_operand_flush': True,
 'internal_arithmetic': {'operand_domain': {'exponent_range': [1, 15], 'signed_zero': True},
                         'addend_domain': 'finite_normal_or_zero',
                         'output_overflow': 'finite_bf16_clamp'},
 'product_rounding': 'accumulator_format',
 'rounding': 'rne',
 'reduction_order': 'index_sequential',
 'reduction_cadence': 'per_step',
 'conversion_contract': {
     'bf16_readout': {'result': 'fp32.raw', 'rule': 'preserve BF16 bits in FP32 bits 31:16'},
     'bf16_pack_exact': {
         'allow_positive_zero': True,
         'bf16_exponent': [1, 254],
         'bf16_fraction_low_zero_bits': 4,
         'packed_exponent': [-6, 7],
         'e8m0_max_finite_code': 254,
         'reciprocal_scale_code_sum': 254,
     },
 },
 'input_domain': {'nonfinite': 'forbid'},
 'output_domain': {'nonfinite': 'forbid'}}

# MXU1 model 47, penguin-perfmodel bb2d5cd rtl-math/src/mxu.rs (ported from
# npu_model b97b2f5 rtl_math.ipt_row). A normalized product
# is sign * sig * 2^(e-7), 128 <= sig < 256. For a nonempty instruction let
# H = 7 + max(e_products, e_nonzero_seed). Each signed magnitude contributes
# floor(sig * 2^(24 + e - H)) to the wrapping i32 sum, including the BF16
# seed. Normalize the sum to BF16 using RNE, then feed that rounded partial
# to the next K32. The empty sum produces positive zero. The scale exponents
# apply only once to the last readout. The OOT binds the supported domains.
ANCHORED = {
    "model": {"engine": "anchored_integer_dot", "version": 47},
    "operand_dtype": "fp8_e4m3", "accumulator_dtype": "bf16", "readout_dtype": "bf16",
    "encoding": {"admitted_codes": [[0, 0], [8, 126], [136, 254]], "finite_max": 448,
                 "rounding": "rne", "underflow": "flush_after_rounding", "zero": "positive"},
    "scale": {"kind": "power_of_two", "exponent": [-127, 127], "sum": [-133, 127],
              "constant_over": "reduction", "restore": "after_last_readout",
              "restored_domain": "finite_normal_or_zero", "bias": "after_output_cast"},
    "reduction_order": "index_sequential", "reduction_cadence": "per_instruction",
    "accumulation": {"instruction_k": TILE, "alignment": "truncating", "overflow": "wrap_i32",
                     "normalization": "short_sum", "continuation": "seed_previous_bf16",
                     "readout": "bf16_rne", "tail": "positive_zero"},
}

NUMERICS = {
    "schema": "merlin.design.nums", "target": "atlas", "formats": FORMATS, "functions": {},
    "reductions": {'fp8_bf16_systolic': {'operand': 'operand', 'partial_sum': 'partial_sum', 'accumulator': 'accumulator', 'result': 'result', 'mac': None, 'add': None, 'readout': None, 'unsupported': 'FP8/BF16 matrix arithmetic is not implemented by the public integer reference.'},
                  'anchored_dot': {'operand': 'operand', 'partial_sum': 'partial_sum',
                                   'accumulator': 'accumulator', 'result': 'result',
                                   'mac': None, 'add': None, 'readout': None, 'policy': ANCHORED,
                                   'unsupported': 'Uses the anchored instruction oracle supplied by the backend.'}},
    "policy": POLICY,
    "tile_functions": {
        "static_pack": "bf16_to_e4m3_rne_flush_saturate_i32_exponent",
        "scaled_bias": {"algorithm": "bf16_scale_pow2_add_bias_truncate",
                        "exponent_sums": [-100, 95], "bias_magnitude_limit": 0x7b00},
        "rectify": "bf16_clamp_sign_bit",
    },
    "unresolved": ["Vector numerics and application quality limits are not migrated."],
}
