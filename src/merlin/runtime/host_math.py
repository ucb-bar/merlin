"""Select the evaluation precision of strict operations in native host code, and expand casts that LLVM lacks."""

from xdsl.dialects import arith, builtin, func, math
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.infra.processes import run


def widen_strict_exp(module) -> int:
    """Evaluate a scalar f32 exponential in f64 and round its result back to f32.

    Using the host's f32 exponential directly can shift a subsequent
    round-to-even quantization across a halfway point by one code. The host
    path uses the wider approximation and retains each surrounding f32 rounding.
    Explicit fast-math operations keep the backend's original evaluation policy.
    """
    count = 0
    for op in list(module.walk()):
        if not isinstance(op, math.ExpOp) or op.result.type != builtin.f32 or op.fastmath.data:
            continue
        extend = arith.ExtFOp(op.operand, builtin.f64)
        evaluate = math.ExpOp(extend)
        evaluate.attributes.update(op.attributes)
        narrow = arith.TruncFOp(evaluate, builtin.f32)
        Rewriter.replace_op(op, [extend, evaluate, narrow])
        count += 1
    return count


# The formats below 16 bits that hold numbers. xDSL states the exponent bits, fraction bits and bias of each.
SMALL_FLOATS = (builtin.Float8E4M3FNType, builtin.Float8E5M2Type, builtin.Float6E3M2FNType, builtin.Float6E2M3FNType,
                builtin.Float4E2M1FNType)
# The scale of a block of such numbers: a power of two, without a sign and without zero.
SCALE = builtin.Float8E8M0FNUType

MOVES = (arith.ConstantOp, arith.BitcastOp, arith.SelectOp)
ANY_BODY = ("linalg.generic", "linalg.map", "linalg.reduce")


def lower_host_math(module, directory, *, timeout=None) -> int:
    """Rewrite the scalar arithmetic of a host program that LLVM cannot compile or would round differently."""
    return (generalize_short_operations(module, directory, timeout=timeout) + widen_short_arithmetic(module)
            + widen_strict_exp(module) + expand_float_casts(module))


def _short(kind):
    return kind == builtin.bf16 or isinstance(kind, (*SMALL_FLOATS, SCALE))


def _computes_short(op):
    """Whether a scalar operation has a short float and does more than move its bits."""
    return (op.name.split(".")[0] in ("arith", "math") and not isinstance(op, MOVES)
            and any(_short(value.type) for value in (*op.operands, *op.results)))


def generalize_short_operations(module, directory, *, timeout=None) -> int:
    """Write the named linalg operations that compute in short floats as ``linalg.generic``.

    MLIR accepts only the standard arithmetic in the body of a named product, so the product must lose its name before
    that arithmetic changes. MLIR generalizes a copy of each operation in a function of its own. The program itself
    does not pass through MLIR here, because xDSL misreads the infinities that MLIR prints.
    """
    from merlin.runtime.artifact import llvm_tool

    named = [op for op in module.walk() if ir.op_name(op).startswith("linalg.") and ir.op_name(op) not in ANY_BODY
             and any(map(_computes_short, op.walk()))]
    if not named:
        return 0
    functions = []
    for number, op in enumerate(named):
        block = Block(arg_types=[value.type for value in op.operands])
        copy = op.clone(dict(zip(op.operands, block.args)))
        block.add_ops([copy, func.ReturnOp(*copy.results)])
        kinds = [value.type for value in op.operands], [value.type for value in op.results]
        functions.append(func.FuncOp(f"named_{number}", kinds, Region(block)))
    source, generic = directory / "named.mlir", directory / "generic.mlir"
    source.write_text(ir.print_generic(builtin.ModuleOp(functions)))
    run([llvm_tool("mlir-opt"), source, "--linalg-generalize-named-ops", "--mlir-print-op-generic", "-o", generic],
        timeout=timeout, log=directory / "generic.log")
    for op, function in zip(named, ir.parse(generic.read_text()).ops, strict=True):
        block = function.body.block
        [found] = [inner for inner in block.ops if isinstance(inner, GenericOp)]
        Rewriter.replace_op(op, found.clone(dict(zip(block.args, op.operands))))
    return len(named)


def widen_short_arithmetic(module) -> int:
    """Compute scalar operations on numbers of 16 bits or less in f32, and round each result once, as PyTorch does.

    LLVM does this itself for bf16, but with a call of ``__truncsfbf2`` for each result (:func:`expand_float_casts`). A cast
    between such a format and f64 also takes the way over f32.
    """
    count = 0
    for op in list(module.walk()):
        cast = isinstance(op, (arith.ExtFOp, arith.TruncFOp))
        if not _computes_short(op) or cast and builtin.f64 not in (op.input.type, op.result.type):
            continue
        ops, operands = [], []
        for value in op.operands:
            if _short(value.type):
                ops.append(arith.ExtFOp(value, builtin.f32))
                value = ops[-1].result
            operands.append(value)
        if cast:
            wide = arith.ExtFOp(operands[0], builtin.f64) if op.result.type == builtin.f64 else arith.TruncFOp(operands[0], builtin.f32)
        else:
            wide = type(op).create(operands=operands, properties=dict(op.properties), attributes=dict(op.attributes),
                                   result_types=[builtin.f32 if _short(value.type) else value.type for value in op.results])
        ops.append(wide)
        results = []
        for old, new in zip(op.results, wide.results, strict=True):
            if _short(old.type):
                ops.append(arith.TruncFOp(new, old.type))
                new = ops[-1].result
            results.append(new)
        Rewriter.replace_op(op, ops, results)
        count += 1
    return count


def expand_float_casts(module) -> int:
    """Compute the casts between f32, bf16, FP8, FP6, FP4 and block scales with integer and f32 operations.

    LLVM has no casts for the formats below 16 bits. On RISC-V its cast from f32 to bf16 calls ``__truncsfbf2``, which the libgcc of
    GCC 13 does not have. MLIR's own expansion (``arith-expand``) narrows to FP8 through f16, which rounds twice. In FP4
    it rounds halfway cases up, and numbers between -0.5 and -0.25 lose their sign. Here every number is first written as
    f32, which is exact, and then rounded once, to the nearest and to even in the middle. LLVM's cast from bf16 to f32 is
    exact and stays.
    """
    count = 0
    for op in list(module.walk()):
        if not isinstance(op, (arith.ExtFOp, arith.TruncFOp)):
            continue
        source, target = kinds = op.input.type, op.result.type
        known = all(kind == builtin.f32 or _short(kind) for kind in kinds)
        if not known or kinds == (builtin.bf16, builtin.f32):
            continue
        ops = []

        def add(new):
            ops.append(new)
            return new.results[0]

        if isinstance(source, SMALL_FLOATS):
            bits = _widen(add, op.input)
        elif isinstance(source, SCALE):
            bits = _widen_scale(add, op.input)
        elif source == builtin.bf16:
            half = add(arith.ExtUIOp(add(arith.BitcastOp(op.input, builtin.i16)), builtin.i32))
            bits = add(arith.ShLIOp(half, _i32(add, 16)))
        else:
            bits = add(arith.BitcastOp(op.input, builtin.i32))
        if isinstance(target, SMALL_FLOATS):
            code = _narrow(add, bits, target)
        elif isinstance(target, SCALE):
            code = _narrow_scale(add, bits)
        elif target == builtin.bf16:
            code = _narrow_bf16(add, bits, op.input if source == builtin.f32 else None)
        else:
            code = bits
        add(arith.BitcastOp(code, target))
        Rewriter.replace_op(op, ops)
        count += 1
    return count


def _i32(add, value):
    return add(arith.ConstantOp.from_int_and_width(value, 32))


def _layout(kind):
    """The fraction bits, the exponent bias, the last code without a sign, and the first that is no finite number."""
    form = kind.SEMANTICS
    last = (1 << form.exponent_bits + form.mantissa_bits) - 1
    first = {builtin.FloatNonfiniteBehavior.IEEE: last >> form.mantissa_bits << form.mantissa_bits,
             builtin.FloatNonfiniteBehavior.NAN_ONLY: last,
             builtin.FloatNonfiniteBehavior.FINITE_ONLY: None}[form.nonfinite]
    return form.mantissa_bits, form.exponent_bias, last, first


def _narrow(add, bits, target):
    """The code of the FP8, FP6 or FP4 number nearest to an f32 number.

    A number that is too large becomes infinity in f8E5M2 and NaN in f8E4M3FN, as in PyTorch, and the largest number in
    the FP6 and FP4 formats, which have neither. NaN has no code there and becomes the largest number too.
    """
    fraction, bias, last, first = _layout(target)
    drop = 23 - fraction
    size = add(arith.AndIOp(bits, _i32(add, 0x7FFFFFFF)))
    # A normal number: add half of the last place, and a bit less if it is even, then drop the other bits.
    odd = add(arith.AndIOp(add(arith.ShRUIOp(size, _i32(add, drop))), _i32(add, 1)))
    rounded = add(arith.AddiOp(add(arith.AddiOp(size, odd)), _i32(add, (1 << drop - 1) - 1)))
    normal = add(arith.SubiOp(add(arith.ShRUIOp(rounded, _i32(add, drop))), _i32(add, 127 - bias << fraction)))
    # A smaller one: next to 2**(24 - bias - fraction), the last place of f32 is that of these small numbers.
    anchor = 24 - bias - fraction
    near = add(arith.AddfOp(add(arith.BitcastOp(size, builtin.f32)),
                            add(arith.ConstantOp(builtin.FloatAttr(2.0**anchor, builtin.f32)))))
    small = add(arith.SubiOp(add(arith.BitcastOp(near, builtin.i32)), _i32(add, 127 + anchor << 23)))
    code = add(arith.SelectOp(add(arith.CmpiOp(size, _i32(add, 128 - bias << 23), "ult")), small, normal))
    code = add(arith.MinUIOp(code, _i32(add, last if first is None else first)))
    if first is not None:
        code = add(arith.SelectOp(add(arith.CmpiOp(size, _i32(add, 0x7F800000), "ugt")), _i32(add, last), code))
    width = target.bitwidth
    sign = add(arith.AndIOp(add(arith.ShRUIOp(bits, _i32(add, 32 - width))), _i32(add, 1 << width - 1)))
    return add(arith.TruncIOp(add(arith.OrIOp(code, sign)), builtin.IntegerType(width)))


def _narrow_bf16(add, bits, number):
    """The upper half of the bits of an f32 number, rounded. Without ``number``, the lower half is known to be zero."""
    if number is None:
        return add(arith.TruncIOp(add(arith.ShRUIOp(bits, _i32(add, 16))), builtin.i16))
    nan = add(arith.CmpfOp(number, number, "une"))
    odd = add(arith.AndIOp(add(arith.ShRUIOp(bits, _i32(add, 16))), _i32(add, 1)))
    rounded = add(arith.AddiOp(bits, add(arith.AddiOp(odd, _i32(add, 0x7FFF)))))
    code = add(arith.TruncIOp(add(arith.ShRUIOp(rounded, _i32(add, 16))), builtin.i16))
    return add(arith.SelectOp(nan, add(arith.ConstantOp.from_int_and_width(0x7FC0, 16)), code))


def _widen(add, number):
    """The bits of the f32 number equal to an FP8, FP6 or FP4 number."""
    fraction, bias, last, first = _layout(number.type)
    width = number.type.bitwidth
    bits = add(arith.ExtUIOp(add(arith.BitcastOp(number, builtin.IntegerType(width))), builtin.i32))
    code = add(arith.AndIOp(bits, _i32(add, last)))
    # With the exponent field of the small format in that of f32, the number is too small by the difference of the
    # biases. This also holds without a leading one, because f32 then has none either.
    field = add(arith.ShLIOp(code, _i32(add, 23 - fraction)))
    finite = add(arith.MulfOp(add(arith.BitcastOp(field, builtin.f32)),
                              add(arith.ConstantOp(builtin.FloatAttr(2.0**(127 - bias), builtin.f32)))))
    size = add(arith.BitcastOp(finite, builtin.i32))
    if first is not None:
        other = add(arith.OrIOp(field, _i32(add, 0x7F800000)))
        size = add(arith.SelectOp(add(arith.CmpiOp(code, _i32(add, first), "ult")), size, other))
    sign = add(arith.ShLIOp(add(arith.AndIOp(bits, _i32(add, 1 << width - 1))), _i32(add, 32 - width)))
    return add(arith.OrIOp(size, sign))


def _narrow_scale(add, bits):
    """The code of the power of two nearest to an f32 number, whose sign is dropped, as in PyTorch.

    The middle of two powers of two goes up. Infinity and NaN become NaN, the code after the largest power of two.
    """
    size = add(arith.AndIOp(bits, _i32(add, 0x7FFFFFFF)))
    # The smallest scale, 2**-127, is half of the smallest normal number of f32 and has no exponent field of its own.
    normal = add(arith.ExtUIOp(add(arith.CmpiOp(size, _i32(add, 1 << 23), "uge")), builtin.i32))
    rounded = add(arith.AddiOp(size, add(arith.AddiOp(normal, _i32(add, (1 << 22) - 1)))))
    code = add(arith.MinUIOp(add(arith.ShRUIOp(rounded, _i32(add, 23))), _i32(add, 255)))
    return add(arith.TruncIOp(code, builtin.i8))


def _widen_scale(add, number):
    """The bits of the f32 number equal to a block scale: the code is its exponent field."""
    code = add(arith.ExtUIOp(add(arith.BitcastOp(number, builtin.i8)), builtin.i32))
    field = add(arith.ShLIOp(code, _i32(add, 23)))
    smallest = add(arith.CmpiOp(code, _i32(add, 0), "eq"))
    number = add(arith.SelectOp(smallest, _i32(add, 1 << 22), field))
    return add(arith.SelectOp(add(arith.CmpiOp(code, _i32(add, 255), "eq")), _i32(add, 0x7FC00000), number))
