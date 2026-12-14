from xdsl.dialects.builtin import DenseArrayBase, IntegerAttr, StringAttr, TensorType, bf16, f8E4M3FN, f32
from xdsl.ir import Dialect
from xdsl.irdl import (
    IRDLOperation, attr_def, irdl_op_definition, operand_def, result_def, traits_def,
    var_operand_def,
)
from xdsl.traits import Pure
from xdsl.interpreter import InterpreterFunctions, impl, register_impls
from xdsl.utils.exceptions import VerifyException
def _fp8_units(bits):
    """Decode E4M3 into integer multiples of 2^-9 on the finite-normal-or-zero domain."""
    exponent = (bits >> 3) & 15
    if exponent == 15:
        raise ValueError("FP8 exponent 15 is outside the selected operand domain")
    if exponent == 0:
        return 0
    magnitude = (8 + (bits & 7)) << (exponent - 1)
    return -magnitude if bits & 128 else magnitude

def _round_acc(value):
    """Round an exact multiple of 2^-18 to eight significant bits, ties to even."""
    magnitude = abs(value)
    shift = max(0, magnitude.bit_length() - 8)
    if shift:
        truncated, remainder = divmod(magnitude, 1 << shift)
        halfway = 1 << (shift - 1)
        magnitude = (truncated + (remainder > halfway or (remainder == halfway and truncated % 2))) << shift
    magnitude = min(magnitude, 255 << 138)  # largest finite BF16, in units of 2^-18
    return -magnitude if value < 0 else magnitude

def _bf16_word(units):
    if units == 0:
        return 0
    magnitude = abs(units)
    top = magnitude.bit_length() - 1
    return ((units < 0) << 15) | ((top - 18 + 127) << 7) | (((magnitude << 7) >> top) & 127)

def tile_product(activation, weight, m, n, k, transposed, *, previous=None):
    """Reduce raw FP8 bytes, optionally continuing a prior little-endian BF16 tile."""
    if not isinstance(activation, bytes) or not isinstance(weight, bytes):
        raise ValueError("expected raw FP8 bytes for both operands")
    if len(activation) != m * k or len(weight) != k * n:
        raise ValueError("operand byte counts differ from the declared tiles")
    if previous is not None and (not isinstance(previous, bytes) or len(previous) != 2 * m * n):
        raise ValueError("expected one previous BF16 tile")
    lhs = [_fp8_units(x) for x in activation]
    rhs = [_fp8_units(x) for x in weight]
    result = bytearray()
    for row in range(m):
        for col in range(n):
            acc = 0
            if previous is not None:
                # Restore the previous word on the same exact 2^-18 grid as the products.
                word = int.from_bytes(previous[len(result):len(result) + 2], "little")
                exponent = (word >> 7) & 255
                acc = ((128 + (word & 127)) << exponent) >> (127 + 7 - 18)
                if word & 0x8000:
                    acc = -acc
                if exponent == 255 or _bf16_word(acc) != word:
                    raise ValueError("previous BF16 value is outside the finite product grid")
            for i in range(k):
                w = rhs[col * k + i if transposed else i * n + col]
                acc = _round_acc(acc + lhs[row * k + i] * w)
            result.extend(_bf16_word(acc).to_bytes(2, "little"))
    return bytes(result)

@irdl_op_definition
class Tile_mxu0_matmul(IRDLOperation):
    name = "atlas_tile.mxu0_matmul"
    lhs = operand_def(TensorType(f8E4M3FN, (32, 32)))
    rhs = operand_def(TensorType(f8E4M3FN, (32, 32)))
    value = result_def(TensorType(bf16, (32, 32)))
    traits = traits_def(Pure())
@register_impls
class TileFunctions(InterpreterFunctions):
    @impl(Tile_mxu0_matmul)
    def eval_mxu0_matmul(self, interpreter, op, args):
        return (tile_product(*args, 32, 32, 32, True),)

# Physical tiles exchanged by the capsule ABI. A BF16 tile is stored as two
# column halves, but computations see a logical 32 by 32 tensor.
FP8 = TensorType(f8E4M3FN, (32, 32))
BF16 = TensorType(bf16, (32, 32))
FP32 = TensorType(f32, (32, 32))


def verify_transfer(value, address):
    if value.type not in (FP8, BF16, FP32):
        raise VerifyException("expected a 32 by 32 capsule wire tile")
    if address.value.data % 32:
        raise VerifyException("wire tile address must align to a 32-byte DMA beat")


@irdl_op_definition
class Load(IRDLOperation):
    name = "atlas_tile.load"
    address = attr_def(IntegerAttr)
    value = result_def(TensorType)

    def verify_(self):
        verify_transfer(self.value, self.address)


@irdl_op_definition
class Store(IRDLOperation):
    name = "atlas_tile.store"
    address = attr_def(IntegerAttr)
    value = operand_def(TensorType)

    def verify_(self):
        verify_transfer(self.value, self.address)


@irdl_op_definition
class Transpose(IRDLOperation):
    name = "atlas_tile.transpose_fp8"
    source = operand_def(FP8)
    value = result_def(FP8)
    traits = traits_def(Pure())


@irdl_op_definition
class OrderedProduct(IRDLOperation):
    name = "atlas_tile.ordered_mxu0"
    panels = var_operand_def(FP8)
    value = result_def(BF16)
    traits = traits_def(Pure())

    def verify_(self):
        if len(self.panels) < 2 or len(self.panels) % 2:
            raise VerifyException("expected interleaved activation and weight panels")


@irdl_op_definition
class VectorBinary(IRDLOperation):
    name = "atlas_tile.vector_binary"
    lhs = operand_def(BF16)
    rhs = operand_def(BF16)
    opcode = attr_def(StringAttr)
    value = result_def(BF16)
    traits = traits_def(Pure())

    def verify_(self):
        if self.opcode.data not in ("vadd_bf16", "vsub_bf16", "vmul_bf16"):
            raise VerifyException("unsupported BF16 binary opcode")


@irdl_op_definition
class Relu(IRDLOperation):
    name = "atlas_tile.relu"
    source = operand_def(BF16)
    preserve_negative_zero = attr_def(IntegerAttr)
    value = result_def(BF16)
    traits = traits_def(Pure())


@irdl_op_definition
class Stitch(IRDLOperation):
    name = "atlas_tile.stitch_rows"
    parts = var_operand_def(BF16)
    ranges = attr_def(DenseArrayBase)
    value = result_def(BF16)
    traits = traits_def(Pure())

    def verify_(self):
        ranges = tuple(self.ranges.iter_values())
        starts, counts = ranges[::2], ranges[1::2]
        if (len(ranges) != 2 * len(self.parts) or not counts or sum(counts) > 32
                or any(start < 0 or count <= 0 or start + count > 32
                       for start, count in zip(starts, counts))):
            raise VerifyException("expected BF16 row intervals that fit in one output tile")


@irdl_op_definition
class Quantize(IRDLOperation):
    name = "atlas_tile.quantize_e4m3fn"
    source = operand_def(FP32)
    limit_bits = attr_def(IntegerAttr)
    threshold_bits = attr_def(IntegerAttr)
    value = result_def(FP8)
    traits = traits_def(Pure())


Tile = Dialect("atlas_tile", [
    Tile_mxu0_matmul, Load, Store, Transpose, OrderedProduct, VectorBinary, Relu,
    Stitch, Quantize,
], [])
