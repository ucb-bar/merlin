"""Atlas lane equations for FP8 conversion and BF16 matrix accumulation."""

from dataclasses import dataclass

from merlin.contracts.numerics.data_format import BF16, E4M3, E8M0, DataFormat

# FP8 has no scale of its own. The instructions that convert it name a scale register.
FORMATS = {"fp8": DataFormat("fp8", E4M3).record("fp8.e4m3.raw"), "bf16": DataFormat("bf16", BF16).record("bf16.raw"),
           "e8m0": DataFormat("e8m0", E8M0).record()}

# MXU0 admits normal operand exponents 1–14 and signed zeros, flushing subnormals.
MXU0_RAW_OPERAND_EXPONENT_RANGE = (1, 14)
MXU0_FLUSH_SUBNORMAL_OPERANDS = True
MXU0_PRESERVE_SIGNED_ZERO = True
# The E4M3 codes that each array multiplies right, as ranges. Both have the same multiplier, which also takes exponent 15. The
# policy above stays below it. Subnormal numbers count as 0, and MXU1 gets no negative zero.
MXU0_OPERANDS = [[0, 0], [8, 126], [128, 128], [136, 254]]
MXU1_OPERANDS = [[0, 0], [8, 126], [136, 254]]

# VFP8PACK packs a BF16 value exactly when its exponent minus the scale lies in [-6, 7]
# and the four fraction bits E4M3 cannot hold are zero.
PACK_EXPONENT_RANGE = (-6, 7)
PACK_DROPPED_FRACTION_BITS = 4
E8M0_MAX_FINITE = 254


@dataclass(frozen=True)
class AtlasMath:
    """Instruction arithmetic for one tile."""
    tile: int

    @staticmethod
    def relu_bf16(x):
        return 0 if x & 0x8000 else x

    @staticmethod
    def exact_pack(value, scale):
        """BF16 values that pack exactly into the compiler's normal E4M3 range."""
        exponent = (value >> 7) & 255
        packed_exponent = exponent - scale
        low, high = PACK_EXPONENT_RANGE
        normal = 0 < exponent < 255 and low <= packed_exponent <= high
        dropped = (1 << PACK_DROPPED_FRACTION_BITS) - 1
        return scale <= E8M0_MAX_FINITE and (value == 0 or (normal and (value & dropped) == 0))

    @staticmethod
    def readout_fp32(value):
        """BF16 bits widen to FP32 bits 31:16."""
        return value << 16

    @property
    def mxu1(self):
        """MXU1 model 47, npu-model b97b2f5 rtl_math.ipt_row.

        A normalized product is sign * sig * 2^(e-7), 128 <= sig < 256. For a nonempty
        instruction let H = 7 + max(e_products, e_nonzero_seed). Each signed magnitude
        contributes floor(sig * 2^(24 + e - H)) to the wrapping i32 sum, including the BF16
        seed. Normalize the sum to BF16 using RNE, then feed that rounded partial to the next
        K32. The empty sum produces positive zero. The scale exponents apply only once to the
        last readout. The OOT binds the supported domains.
        """
        return {
            "model": {"engine": "anchored_integer_dot", "version": 47},
            "operand_dtype": "fp8_e4m3", "accumulator_dtype": "bf16", "readout_dtype": "bf16",
            "encoding": {"admitted_codes": MXU1_OPERANDS, "finite_max": 448,
                         "rounding": "rne", "underflow": "flush_after_rounding", "zero": "positive"},
            "scale": {"kind": "power_of_two", "exponent": [-127, 127], "sum": [-133, 127],
                      "constant_over": "reduction", "restore": "after_last_readout",
                      "restored_domain": "finite_normal_or_zero", "bias": "after_output_cast"},
            "reduction_order": "index_sequential", "reduction_cadence": "per_instruction",
            "accumulation": {"instruction_k": self.tile, "alignment": "truncating", "overflow": "wrap_i32",
                             "normalization": "short_sum", "continuation": "seed_previous_bf16",
                             "readout": "bf16_rne", "tail": "positive_zero"},
        }

    @property
    def policy(self):
        """Round the running sum at every MXU0 PE."""
        low, high = PACK_EXPONENT_RANGE
        return {
            "model": {"engine": "finite_binary_reference"},
            "operand_dtype": "fp8_e4m3", "accumulator_dtype": "bf16", "readout_dtype": "bf16",
            "subnormal_operand_flush": MXU0_FLUSH_SUBNORMAL_OPERANDS,
            "internal_arithmetic": {
                "operand_domain": {"exponent_range": list(MXU0_RAW_OPERAND_EXPONENT_RANGE),
                                   "signed_zero": MXU0_PRESERVE_SIGNED_ZERO},
                "addend_domain": "finite_normal_or_zero", "output_overflow": "finite_bf16_clamp",
            },
            "product_rounding": "accumulator_format", "rounding": "rne",
            "reduction_order": "index_sequential", "reduction_cadence": "per_step",
            "conversion_contract": {
                "bf16_readout": {"result": "fp32.raw", "rule": "preserve BF16 bits in FP32 bits 31:16"},
                "bf16_pack_exact": {
                    "allow_positive_zero": True, "bf16_exponent": [1, 254],
                    "bf16_fraction_low_zero_bits": PACK_DROPPED_FRACTION_BITS, "packed_exponent": [low, high],
                    "e8m0_max_finite_code": E8M0_MAX_FINITE, "reciprocal_scale_code_sum": E8M0_MAX_FINITE,
                },
            },
            "input_domain": {"nonfinite": "forbid"}, "output_domain": {"nonfinite": "forbid"},
        }


# Portable names for the lane equations of relu_bf16 and VFP8PACK.
ELEMENTWISE = {
    "relu": {"format": "bf16", "rounding": "nearest_even", "operations": ["clear_negative_bf16"]},
    "pack_fp8": {"format": "bf16", "rounding": "nearest_even", "operations": ["scaled_e4m3_rne"]},
}

# How far a result of the vector unit may be from the exact one. This is a current heuristic, to be refined later. The
# tables of the RTL keep it for every operand inside of the domains in isa_operations.py. The absolute part is the
# smallest normal number.
VECTOR_TOLERANCE = {"relative": 0.02, "absolute": 2.0**-126}
TOLERANCES = {
    "vector": VECTOR_TOLERANCE,
    # The error of the tables for sine and cosine grows with the operand, and all three give 0 for a small one.
    "sine": {"relative": 0.02, "absolute": 2.0**-8}, "tanh": {"relative": 0.02, "absolute": 2.0**-14},
    # The converters between FP8 and BF16 round correctly, except that a subnormal number of either format counts as 0 and that
    # a number beyond the format becomes its largest one. The absolute part is the smallest normal FP8 number.
    "fp8": {"relative": 0.0, "absolute": 2.0**-6},
}


def _reduction(**extra):
    return {"operand": "fp8", "partial_sum": "bf16", "accumulator": "bf16", "result": "bf16",
            "mac": None, "add": None, "readout": None, **extra}


def numerics(tile):
    math = AtlasMath(tile)
    return {
        "schema": "merlin.design.nums", "target": "atlas",
        "formats": FORMATS,
        "functions": {},
        "reductions": {
            "fp8_bf16_systolic": _reduction(
                unsupported="FP8/BF16 matrix arithmetic is not implemented by the public integer reference."),
            "anchored_dot": _reduction(
                policy=math.mxu1, unsupported="Uses the anchored instruction oracle supplied by the backend."),
        },
        # MXU0 rounds the running sum to BF16 after every product, MXU1 aligns all products of a tile first.
        "products": {
            "mxu0": {"sums": [[8, 7]], "overflow": "saturate", "total": "bf16", "operands": MXU0_OPERANDS},
            "mxu1": {"sums": [[8, 7]], "overflow": "saturate", "total": "bf16", "operands": MXU1_OPERANDS,
                     "model": "anchored_integer_dot"},
        },
        "policy": math.policy, "elementwise": ELEMENTWISE, "tolerances": TOLERANCES,
        "unresolved": ["Other vector numerics and application quality limits are not migrated."],
    }
