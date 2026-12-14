"""Recognize legal source computations and lower their SSA values to wire tiles."""

from dataclasses import dataclass
from functools import cache
from itertools import product
import json
from math import copysign
import os
from pathlib import Path
from struct import pack, unpack

from xdsl.context import Context
from xdsl.dialects.builtin import (
    Builtin, DenseArrayBase, IntegerAttr, ModuleOp, StringAttr, bf16, f8E4M3FN, f32, i64,
)
from xdsl.dialects.func import Func, FuncOp, ReturnOp
from xdsl.dialects.tensor import Tensor
from xdsl.ir import BlockArgument, SSAValue
from xdsl.ir.affine import AffineMap, AffineDimExpr, AffineConstantExpr
from xdsl.parser import Parser

from ...dialect.tile import tile

PASS = "convert-input-to-atlas-tile"
SIDE = 32
WIRE_TYPES = {"uint8": tile.FP8, "uint16": tile.BF16, "float32": tile.FP32}
WIRE_BYTES = {"uint8": 1024, "uint16": 2048, "float32": 4096}
INPUT_WIRE_DTYPES = {f8E4M3FN: "uint8", bf16: "uint16", f32: "float32"}
BINARY = {
    "arith.addf": "vadd_bf16",
    "arith.subf": "vsub_bf16",
    "arith.mulf": "vmul_bf16",
}
RESHAPES = {"tensor.collapse_shape", "tensor.expand_shape"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def name(op):
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def shape(value):
    return value.type.get_shape()


def element(value):
    return value.type.element_type


def attr(op, key):
    return op.properties[key] if key in op.properties else op.attributes[key]


def array(op, key):
    return tuple(attr(op, key).iter_values())


def round_up(length):
    return (length + SIDE - 1) // SIDE


def coordinates(dimensions):
    return product(*(range(length) for length in dimensions))


@dataclass(frozen=True)
class Slot:
    address: int
    shape: tuple
    dtype: str
    transpose: bool

    @classmethod
    def from_json(cls, descriptor):
        return cls(descriptor["address"], tuple(descriptor["shape"]),
                   descriptor["dtype"], descriptor["transpose"])

    def grid(self):
        if len(self.shape) == 1:
            return (), 1, round_up(self.shape[0])
        *prefix, rows, cols = self.shape
        if self.transpose:
            rows, cols = cols, rows
        return tuple(prefix), round_up(rows), round_up(cols)

    def tile_address(self, batch, row, col):
        prefix, rows, cols = self.grid()
        require(len(prefix) == len(batch) and 0 <= row < rows and 0 <= col < cols,
                "tile outside physical slot")
        index = 0
        for coordinate, length in zip(batch, prefix, strict=True):
            require(0 <= coordinate < length, "batch outside physical slot")
            index = index * length + coordinate
        return self.address + ((index * rows + row) * cols + col) * WIRE_BYTES[self.dtype]


def expression(value, block=None, inputs=()):
    if isinstance(value, BlockArgument):
        require(value.block is block and value.index < len(inputs),
                "unexpected generic output argument in arithmetic")
        return inputs[value.index]
    op = value.owner
    kind = name(op)
    if kind == "arith.constant":
        return ("constant", attr(op, "value").value.data)
    args = tuple(expression(arg, block, inputs) for arg in op.operands)
    if kind == "arith.cmpf":
        return ("cmpf", attr(op, "predicate").value.data, *args)
    return (kind, *args)


@cache
def body(value):
    """Read the scalar expression of a one-result parallel generic."""
    op = value.owner
    if isinstance(value, BlockArgument) or name(op) != "linalg.generic":
        return None
    block = op.regions[0].block
    require(name(block.last_op) == "linalg.yield", "expected a generic yield")
    return expression(block.last_op.operands[0], block, tuple(op.operands[:-1]))


def arguments(value, operator):
    expr = body(value)
    require(isinstance(expr, tuple) and expr[0] == operator,
            f"expected {operator} in the source reduction")
    return expr[1:]


def is_zero(expr):
    return expr == ("constant", 0.0) and copysign(1.0, expr[1]) == 1.0


def widening(value):
    expr = body(value)
    if isinstance(expr, tuple) and expr[0] == "arith.extf":
        return expr[1]
    return value


def maps(value):
    return tuple(amap.data for amap in attr(value.owner, "indexing_maps"))


def match_relu(expr, predicate):
    if not isinstance(expr, tuple) or expr[0] != "arith.select":
        return None
    _, condition, zero, value = expr
    if not is_zero(zero):
        return None
    if predicate == ("cmpf", 4) and condition == (*predicate, value, zero):
        return value
    if predicate == ("cmpf", 2) and condition == (*predicate, zero, value):
        return value
    return None


@dataclass(frozen=True)
class Operand:
    value: SSAValue
    batch: tuple
    transpose: bool


@dataclass(frozen=True)
class Matrix:
    lhs: Operand
    rhs: Operand
    k: int


def operand(value, transpose):
    """Trace a reduction operand through its source views to an FP8 carrier."""
    batch = ()
    while not isinstance(value, BlockArgument):
        op = value.owner
        kind = name(op)
        if kind == "linalg.transpose":
            require(array(op, "permutation") == (1, 0), "unsupported transpose")
            transpose = not transpose
        elif kind == "tensor.extract_slice":
            offsets = array(op, "static_offsets")
            sizes = array(op, "static_sizes")
            require(offsets[-2:] == (0, 0) and all(n == 1 for n in sizes[:-2])
                    and sizes[-2:] == shape(op.operands[0])[-2:]
                    and all(s == 1 for s in array(op, "static_strides")),
                    "expected a full matrix batch slice")
            batch = offsets[:-2]
        elif kind not in RESHAPES:
            break
        value = op.operands[0]
    require(element(value) == f8E4M3FN, "MXU0 requires an FP8 carrier")
    return Operand(value, batch, transpose)


def panel_source(value):
    op = value.owner
    require(name(op) == "tensor.extract_slice", "expected a reduction panel slice")
    offsets = array(op, "static_offsets")
    sizes = array(op, "static_sizes")
    source, = op.operands
    require(len(offsets) == 2 and offsets[0] == 0 and sizes == (shape(source)[0], 1)
            and array(op, "static_strides") == (1, 1), "invalid reduction slice")
    return source, offsets[1]


def ordered_product(steps, logical, tile_mnk):
    require(tuple(tile_mnk) == (SIDE, SIDE, SIDE), "unsupported MXU0 tile")
    m, n, k = logical
    require(len(steps) == k, "incomplete ordered reduction witness")
    previous = None
    carriers = None
    for i, result in enumerate(steps):
        added, = arguments(result, "arith.truncf")
        acc, term = arguments(added, "arith.addf")
        acc, = arguments(acc, "arith.extf")
        require(element(result) == bf16 and shape(result) == (m, n), "incorrect BF16 reduction")
        if previous is None:
            seed = acc.owner
            require(name(seed) == "tensor.splat"
                    and is_zero(expression(seed.operands[0])), "MXU0 requires positive-zero seed")
        else:
            require(acc is previous, "accumulator does not follow the ordered reduction")
        a, w = arguments(term, "arith.mulf")
        zero = AffineConstantExpr(0)
        require(maps(term) == (AffineMap(2, 0, (AffineDimExpr(0), zero)),
                               AffineMap(2, 0, (zero, AffineDimExpr(1))),
                               AffineMap.identity(2)),
                "expected a scalar outer product")
        require(name(w.owner) == "linalg.transpose" and array(w.owner, "permutation") == (1, 0),
                "expected transposed weight slice")
        lhs, ai = panel_source(a)
        rhs, wi = panel_source(w.owner.operands[0])
        require(ai == wi == i, "non-increasing reduction indices")
        require(shape(lhs) == (m, k) and shape(rhs) == (n, k), "inconsistent reduction extents")
        pair = (operand(widening(lhs), False), operand(widening(rhs), False))
        require(carriers is None or pair == carriers, "reduction changes its operand bindings")
        carriers = pair
        previous = result
    return Matrix(*carriers, k)


def clamp_input(expr):
    # select(x > hi, hi, select(x < lo, lo, x))
    tag, comparison, upper, low = expr
    low_tag, low_comparison, lower, original = low
    require(tag == low_tag == "arith.select" and comparison == ("cmpf", 2, low, upper)
            and low_comparison == ("cmpf", 4, original, lower)
            and upper[0] == lower[0] == "constant" and upper[1] == -lower[1],
            "unsupported quantizer clamp")
    return original, upper[1]


def quantizer(value, proof, args):
    outer, = arguments(value, "arith.truncf")
    choice, outer_limit = clamp_input(body(outer))
    tag, predicate, zero, clipped = body(choice)
    cmp_tag, predicate_code, absolute, cutoff = body(predicate)
    threshold = cutoff.owner
    require(tag == "arith.select" and cmp_tag == "cmpf" and predicate_code == 4
            and arguments(absolute, "math.absf") == (clipped,)
            and name(threshold) == "tensor.splat", "unsupported quantizer flush")
    zero_lhs, zero_rhs = arguments(zero, "arith.mulf")
    require(zero_lhs is clipped and name(zero_rhs.owner) == "tensor.splat"
            and is_zero(expression(zero_rhs.owner.operands[0])), "quantizer must preserve zero sign")
    original, limit = clamp_input(body(clipped))
    _, threshold_value = expression(threshold.operands[0])
    require(original is args[proof["source_argument"]] and element(original) == f32
            and 0 < threshold_value <= 2**-6 and limit <= outer_limit
            and 0 < limit <= 240, "unsupported quantizer parameters")
    return original, limit, threshold_value


class Lowering:
    def __init__(self, function, abi, dispatch):
        self.args = tuple(function.body.block.args)
        self.source_ops = tuple(function.body.block.ops)
        self.inputs = tuple(Slot.from_json(slot) for slot in abi["inputs"])
        self.outputs = tuple(Slot.from_json(slot) for slot in abi["outputs"])
        self.ops = []
        self.matrices = {}
        self.quantizers = {}
        self.core = cache(self.core)
        self.fp8_tile = cache(self.fp8_tile)
        self.vectors = {c["instruction"].lower() for c in dispatch.get("conditional_vectors", ())}
        self.epilogues = {}
        self.bind(dispatch)

    def at(self, index):
        return self.source_ops[index].results[0]

    def bind(self, dispatch):
        for candidate in (*dispatch.get("conditional_matrices", ()),
                          *dispatch.get("conditional_candidates", ())):
            require(candidate["mapping"] == "mxu0_matmul", "expected MXU0 dispatch")
            steps = tuple(self.at(idx) for idx in candidate["source_steps"])
            logical = (*shape(steps[-1]), candidate["k"]) if "k" in candidate else candidate["logical_mnk"]
            matrix = ordered_product(steps, logical, candidate["tile_mnk"])
            if "operand_bindings" in candidate:
                actual = [[self.args.index(ref.value), *ref.batch] for ref in (matrix.lhs, matrix.rhs)]
                require(actual == candidate["operand_bindings"], "dispatch bindings disagree with SSA")
            self.matrices[steps[-1]] = matrix
            for role in ("bias", "subtract", "scale"):
                if role + "_op" in candidate:
                    self.epilogues[self.at(candidate[role + "_op"])] = (
                        candidate["instruction"].lower(), steps[-1],
                        self.args[candidate[role + "_argument"]],
                    )
            for proof in candidate.get("operand_proofs", ()):
                carrier = self.at(proof["carrier_op"])
                require(carrier in (matrix.lhs.value, matrix.rhs.value), "unrelated quantizer proof")
                self.quantizers[carrier] = quantizer(carrier, proof, self.args)
        for candidate in dispatch.get("rewrite_candidates", ()):
            require(candidate["mapping"] == "mxu0_matmul" and candidate["rule"] == "tile-rows",
                    "unsupported direct tile rewrite")
            require(name(self.at(candidate["root"]).owner) == "tensor.concat", "expected row concat")
        if dispatch.get("rewrite_candidates"):
            for op in self.source_ops:
                if name(op) == "atlas_tile.mxu0_matmul":
                    a, w = op.operands
                    self.matrices[op.results[0]] = Matrix(operand(a, False), operand(w, False), shape(a)[1])

    def append(self, cls, operands=(), result=None, **attributes):
        op = cls.create(operands=operands, result_types=() if result is None else (result,),
                        attributes=attributes)
        self.ops.append(op)
        return op.results[0] if result is not None else None

    def load(self, slot, batch, row, col):
        return self.append(tile.Load, result=WIRE_TYPES[slot.dtype],
                           address=IntegerAttr(slot.tile_address(batch, row, col), i64))

    def fp8_tile(self, ref, row, col):
        value = ref.value
        if isinstance(value, BlockArgument):
            slot = self.inputs[value.index]
            load_row, load_col = (col, row) if ref.transpose != slot.transpose else (row, col)
            data = self.load(slot, ref.batch, load_row, load_col)
            on_wire_transposed = slot.transpose
        else:
            load_row, load_col = (col, row) if ref.transpose else (row, col)
            data = self.core(value, ref.batch, load_row, load_col)
            on_wire_transposed = False
        if ref.transpose != on_wire_transposed:
            data = self.append(tile.Transpose, (data,), tile.FP8)
        return data

    def core(self, value, batch, row, col):
        if isinstance(value, BlockArgument):
            slot = self.inputs[value.index]
            if slot.dtype == "uint8":
                return self.fp8_tile(Operand(value, batch, False), row, col)
            require(not slot.transpose, "unsupported transposed non-FP8 input")
            return self.load(slot, batch, row, col)
        if value in self.matrices:
            matrix = self.matrices[value]
            operands = []
            for panel in range(round_up(matrix.k)):
                operands += [self.fp8_tile(matrix.lhs, row, panel),
                             self.fp8_tile(matrix.rhs, col, panel)]
            return self.append(tile.OrderedProduct, operands, tile.BF16)
        if value in self.quantizers:
            original, limit, threshold = self.quantizers[value]
            source = self.core(original, batch, row, col)
            def bits(x):
                return IntegerAttr(unpack("<I", pack("<f", x))[0], i64)

            return self.append(tile.Quantize, (source,), tile.FP8,
                               limit_bits=bits(limit), threshold_bits=bits(threshold))
        expr = body(value)
        require(expr is not None, f"no tile lowering for {name(value.owner)}")
        if expr[0] == "arith.extf" and element(expr[1]) == bf16:
            return self.core(expr[1], batch, row, col)
        if expr[0] == "arith.select":
            source = match_relu(expr, ("cmpf", 4)) or match_relu(expr, ("cmpf", 2))
            require(source is not None, "unsupported ReLU expression")
            return self.relu(source, batch, row, col, preserve=True)
        if expr[0] == "arith.addf" and element(value) == bf16:
            _, lhs, rhs = expr
            if name(rhs.owner) == "tensor.splat" and is_zero(expression(rhs.owner.operands[0])):
                source = match_relu(body(lhs), ("cmpf", 4))
                require(source is not None and "vrelu" in self.vectors, "invalid positive-zero ReLU")
                return self.relu(source, batch, row, col, preserve=False)
        require(expr[0] == "arith.truncf" and element(value) == bf16,
                "expected BF16 narrowing for vector arithmetic")
        wide = expr[1]
        expr = body(wide)
        high16 = expr[0] == "arith.bitcast"
        if high16:
            bits, = expr[1:]
            raw, mask = arguments(bits, "arith.andi")
            require(mask == ("constant", -65536), "expected high-half mask")
            wide, = arguments(raw, "arith.bitcast")
            expr = body(wide)
        binary, lhs, rhs = expr
        opcode = BINARY[binary]
        require(high16 == (binary != "arith.mulf"), "unexpected BF16 vector readout")
        lhs, rhs = widening(lhs), widening(rhs)
        require(opcode in self.vectors or self.epilogues.get(value) == (opcode, lhs, rhs),
                "vector dispatch unavailable for these operands")
        identity = AffineMap.identity(2)
        require(maps(wide) == (identity, AffineMap(2, 0, (AffineDimExpr(1),)), identity),
                "expected a column broadcast")
        require(element(lhs) == element(rhs) == bf16 and shape(rhs) == (shape(value)[-1],),
                "expected a BF16 column operand")
        left = self.core(lhs, batch, row, col)
        right = self.core(rhs, (), 0, col)
        return self.append(tile.VectorBinary, (left, right), tile.BF16, opcode=StringAttr(opcode))

    def relu(self, value, batch, row, col, preserve):
        # An MXU reduction starts at +0. Finite BF16 column addition cannot
        # make -0 when one operand cannot be -0, including with high-half
        # readout: the least nonzero difference is one BF16 subnormal.
        epilogue = self.epilogues.get(value)
        positive_zero_only = value in self.matrices or (
            epilogue is not None and epilogue[0] == "vadd_bf16" and epilogue[1] in self.matrices
        )
        source = self.core(value, batch, row, col)
        return self.append(tile.Relu, (source,), tile.BF16,
                           preserve_negative_zero=IntegerAttr(int(preserve and not positive_zero_only), i64))

    def rows(self, value, flat_row, col, count):
        """Resolve a logical row interval into ranges of physical tiles."""
        if not isinstance(value, BlockArgument):
            op = value.owner
            kind = name(op)
            if kind in RESHAPES:
                # A flatten/expand pair preserves the linear row interval.
                origin = op.operands[0]
                while not isinstance(origin, BlockArgument) and name(origin.owner) in RESHAPES:
                    origin = origin.owner.operands[0]
                require(shape(origin)[-1] == shape(value)[-1], "reshape changes row width")
                return self.rows(origin, flat_row, col, count)
            if kind == "tensor.concat":
                require(attr(op, "dim").value.data == 0 and len(shape(value)) == 2,
                        "expected a row concatenation")
                parts = []
                for part in op.operands:
                    height = shape(part)[0]
                    if flat_row < height:
                        take = min(count, height - flat_row)
                        parts.extend(self.rows(part, flat_row, col, take))
                        count -= take
                        if count == 0:
                            return parts
                        flat_row = 0
                    else:
                        flat_row -= height
                raise ValueError("row interval exceeds concatenation")
            if kind == "tensor.extract_slice":
                row, start_col = array(op, "static_offsets")
                require(start_col == 0 and array(op, "static_strides") == (1, 1),
                        "expected a contiguous full-width row slice")
                return self.rows(op.operands[0], flat_row + row, col, count)
        prefix = shape(value)[:-2]
        batch_index, row = divmod(flat_row, shape(value)[-2])
        batch = []
        for dim in reversed(prefix):
            batch_index, index = divmod(batch_index, dim)
            batch.append(index)
        require(batch_index == 0, "row interval exceeds tensor")
        tile_row, start = divmod(row, SIDE)
        take = min(count, SIDE - start, shape(value)[-2] - row)
        data = self.core(value, tuple(reversed(batch)), tile_row, col)
        rest = self.rows(value, flat_row + take, col, count - take) if count > take else []
        return [(data, start, take), *rest]

    def lower(self):
        ret = self.source_ops[-1]
        require(isinstance(ret, ReturnOp) and len(ret.operands) == len(self.outputs),
                "output descriptors must match the function return")
        require(tuple(slot.shape for slot in self.inputs) == tuple(map(shape, self.args)),
                "input descriptors must match function arguments")
        require(all(slot.dtype == INPUT_WIRE_DTYPES[element(arg)]
                    for slot, arg in zip(self.inputs, self.args, strict=True)),
                "input descriptors must match function dtypes")
        for value, slot in zip(ret.operands, self.outputs, strict=True):
            require(slot.shape == shape(value) and not slot.transpose, "unsupported output layout")
            prefix, rows, cols = slot.grid()
            for batch_num, batch in enumerate(coordinates(prefix)):
                for row, col in coordinates((rows, cols)):
                    start = row * SIDE
                    height = slot.shape[-2]
                    parts = self.rows(value, batch_num * height + start, col, min(SIDE, height - start))
                    data = parts[0][0]
                    if len(parts) != 1 or parts[0][1] != 0:
                        data = self.append(tile.Stitch, tuple(part for part, _, _ in parts), tile.BF16,
                                           ranges=DenseArrayBase.from_list(i64, [
                                               x for _, offset, count in parts for x in (offset, count)
                                           ]))
                    require(data.type == WIRE_TYPES[slot.dtype], "return wire dtype differs from SSA")
                    self.append(tile.Store, (data,), address=IntegerAttr(
                        slot.tile_address(batch, row, col), i64))
        module = ModuleOp(self.ops)
        module.verify()
        return str(module)


def entry_function(text):
    ctx = Context(allow_unregistered=True)
    for dialect in (Builtin, Func, Tensor, tile.Tile):
        ctx.load_dialect(dialect)
    module = Parser(ctx, text).parse_module()
    forward, = (op for op in module.ops if isinstance(op, FuncOp) and op.sym_name.data == "forward")
    return forward


def convert(text: str) -> str:
    forward = entry_function(text)
    abi = json.loads(Path(os.environ["ATLAS_TENSOR_ABI"]).read_text())
    dispatch = json.loads(Path(os.environ["MERLIN_DISPATCH_CANDIDATES"]).read_text())
    require(abi["abi"] == "atlas.capsules.tiled", "unexpected tensor ABI")
    try:
        return Lowering(forward, abi, dispatch).lower()
    finally:
        body.cache_clear()
