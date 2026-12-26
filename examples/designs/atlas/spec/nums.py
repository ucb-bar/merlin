"""Atlas lane equations for FP8 conversion and BF16 matrix accumulation."""

from dataclasses import dataclass

from merlin.contracts import floating

OPERAND, ACCUMULATOR = floating("fp8.e4m3.raw", 8), floating("bf16.raw", 16)

# MXU0 admits normal operand exponents 1–14 and signed zeros, flushing subnormals.
MXU0_RAW_OPERAND_EXPONENT_RANGE = (1, 14)
MXU0_FLUSH_SUBNORMAL_OPERANDS = True
MXU0_PRESERVE_SIGNED_ZERO = True
BF16_SIGN = 0x8000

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
        return 0 if x & BF16_SIGN else x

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
            "encoding": {"admitted_codes": [[0, 0], [8, 126], [136, 254]], "finite_max": 448,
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


# VectorEngine at 0079c054 takes the high half of the FP32 add/sub result.
# MulRec instead rounds the product to BF16 nearest even.
BF16_READOUT = {"add": "high16", "sub": "high16", "mul": "bf16_rne"}

# Source policies for a complete logical reduction. Panel widths come from
# the mapping. The raw instruction always receives E4M3 and a BF16 seed.
MXU1_QUANTIZATION = {
    "default": "tensor",
    "recipes": {
        "tensor": {"activation": "static", "activation_rule": "reference",
                   "weight": "tensor", "weight_rule": "reference", "qkv": "reference", "probability": "reference"},
        "tile_static": {"activation": "static", "activation_rule": "reference",
                        "weight": "panel", "weight_rule": "never_clip", "qkv": "reference", "probability": -8},
        "tile_vpu": {"activation": "static", "activation_rule": "reference",
                     "weight": "panel", "weight_rule": "never_clip", "qkv": "reference", "probability": -8,
                     "softmax": "bf16_tree32_q12"},
        "tile_dynamic": {"activation": "block", "activation_rule": "never_clip",
                         "weight": "panel", "weight_rule": "never_clip", "qkv": "never_clip", "probability": "never_clip"},
    },
    "weight_optimizers": ["none", "awq", "gptq", "awq_gptq"],
}


def _reduction(**extra):
    return {"operand": "operand", "partial_sum": "partial_sum", "accumulator": "accumulator", "result": "result",
            "mac": None, "add": None, "readout": None, **extra}


def numerics(tile):
    math = AtlasMath(tile)
    return {
        "schema": "merlin.design.nums", "target": "atlas",
        "formats": {"operand": OPERAND, "partial_sum": ACCUMULATOR, "accumulator": ACCUMULATOR, "result": ACCUMULATOR},
        "functions": {},
        "quantization": {"anchored_dot": MXU1_QUANTIZATION},
        "reductions": {
            "fp8_bf16_systolic": _reduction(
                unsupported="FP8/BF16 matrix arithmetic is not implemented by the public integer reference."),
            "anchored_dot": _reduction(
                policy=math.mxu1, unsupported="Uses the anchored instruction oracle supplied by the backend."),
        },
        "policy": math.policy,
        "unresolved": ["Vector numerics and application quality limits are not migrated."],
    }
