"""One operation of an ISA on whole tensors, as a placed function of standard MLIR.

The function takes and returns tensors of ``group`` rows with ``element`` numbers each. Its attributes name the operation in the
ISA view of the design (``mapping``) and the computations it does (``computation``), and its body says the same in linalg::

    func.func private @__merlin_dispatch_0(%a: tensor<8x32xbf16>, %b: tensor<8xbf16>) -> tensor<8x32xbf16>
        attributes {merlin.placement = {kind = "operation", unit = "...", mapping = "vpu_mul_broadcast",
                                        computation = ["mul"], ...}}

An operand is the whole tensor, one number for each row (``group``), one row that is the same for each group (``element``), or a
number that the program knows. The operation in the ISA may only take whole tensors. Then the compiler repeats the operand, and
it does so on the way to the device, where it costs no arithmetic. The compiler also cuts the tensors into pieces that the
hardware takes (:func:`merlin.contracts.isa.operations.largest`), and fills up the last one.

The body computes in FP32 and rounds each result once. A design with a ``tolerance`` for the operation may be that far off.

A conversion between two float formats can have a scale, which is a number of the program: ``quantize`` divides by it, then limits
the result to the range of the narrow format and rounds it, and ``dequantize`` multiplies by it. Without one it is 1.

An operation on integers computes in int32, and its results have to be equal. If it scales a number and rounds it to int8, it does
that in FP32: ``fptosi(min(max(roundeven(sitofp(x) * scale), -128), 127))``.

An operation can also pool an image (:mod:`merlin.compiler.interface.pooling`), move a matrix or a part of one
(:mod:`merlin.compiler.interface.movement`), or multiply two matrices of small floats (:mod:`merlin.compiler.interface.product`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import frexp, inf, isfinite

from xdsl.dialects import arith, func, linalg, math, tensor
from xdsl.dialects.builtin import (AffineMapAttr, ArrayAttr, BFloat16Type, Float8E4M3FNType, Float8E5M2Type, Float16Type,
                                   FloatAttr, IntegerAttr, IntegerType, StringAttr, TensorType, f32, i8, i32)
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.ir import Block, Region, SSAValue
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.movement import INSERT, SLICE, TRANSPOSE, Move, move_of
from merlin.compiler.interface.pooling import Pool, pool_of
from merlin.compiler.interface.product import Product, product_of
from merlin.contracts.isa.computations import COMPUTATIONS, REDUCTION, computation_of
from merlin.contracts.isa.realize import definition, is_number
from merlin.contracts.numerics.data_format import BF16, F16, F32

KIND = "operation"
WHOLE, GROUP, ELEMENT = (0, 1), (0,), (1,)      # the loops that an operand depends on
NAMES = {WHOLE: "whole", GROUP: "group", ELEMENT: "element"}
ELEMENTS = {str(kind): kind for kind in (BFloat16Type(), Float16Type(), Float8E4M3FNType(), Float8E5M2Type(), f32, i8, i32)}
FLOATS = {kind.mlir: kind for kind in (BF16, F16, F32)}
LARGEST = {"f8E4M3FN": 448.0, "f8E5M2": 57344.0}
INTEGERS = {"add": arith.AddiOp, "sub": arith.SubiOp, "mul": arith.MuliOp, "max": arith.MaxSIOp, "min": arith.MinSIOp}
SCALED = {"quantize": "div", "dequantize": "mul"}        # what a conversion does with its scale
COMBINE = {"reduce_sum": ("add", 0.0), "reduce_max": ("max", -inf), "reduce_min": ("min", inf), "reduce_prod": ("mul", 1.0)}
SCALARS = {computation_of(op.name): op for dialect in (math.Math, arith.Arith) for op in dialect.operations
           if op.name.startswith("math.") and op.name not in ("math.absi", "math.fpowi", "math.ipowi")
           or op.name in ("arith.addf", "arith.subf", "arith.mulf", "arith.divf", "arith.negf", "arith.maximumf",
                          "arith.minimumf")}


@dataclass(frozen=True)
class Step:
    """What a placed function computes. An operand is the loops that it depends on, or a number."""
    operation: str
    computation: tuple[str, ...]
    operands: tuple
    group: int
    element: int
    elements: tuple[str, str]       # MLIR types of the operands and of the first result
    leading: bool = False           # a reduction over the groups, which leaves one number for each element
    keeps: bool = False             # it also returns what it reduces

    @property
    def reduces(self):
        return COMPUTATIONS[self.computation[-1]].group == REDUCTION

    @property
    def sizes(self):
        return self.group, self.element

    @property
    def arguments(self):
        """The loops of each operand that is a tensor."""
        return [operand for operand in self.operands if not is_number(operand)]

    def types(self):
        """The types of the function: what it takes and what it returns."""
        def shaped(loops, element):
            return TensorType(ELEMENTS[element], [self.sizes[loop] for loop in loops])

        before, after = self.elements
        kept = [shaped(WHOLE, after)] if self.keeps or not self.reduces else []
        return ([shaped(loops, before) for loops in self.arguments],
                kept + ([shaped(ELEMENT if self.leading else GROUP, after)] if self.reduces else []))

    def record(self):
        return {"operation": self.operation, "computation": list(self.computation),
                "operands": [operand if is_number(operand) else NAMES[operand] for operand in self.operands],
                "group": self.group, "element": self.element, "elements": list(self.elements),
                **({"reduces": "group" if self.leading else "element"} if self.reduces else {})}


def rounded(number, element):
    """A number of the program in the format of the operation. A finite one stays finite: the lowest number of FP32, which hides a
    place from attention, would become -inf in BF16, and 0 times that is NaN."""
    kind = FLOATS.get(element)
    return kind.decode(kind.encode(number)) if kind and isfinite(number) else number


def in_range(number, element):
    """Is ``rounded`` close to this number? It is not for one that is far beyond the format, such as 1 / 1e-39."""
    return element not in FLOATS or not isfinite(number) or abs(number) < 2.0 ** frexp(FLOATS[element].max)[1]


def scalar(block, name, arguments):
    """Add the scalar operations for one computation to ``block``. An argument is a value in FP32 or int32, or a number."""
    kind = next((argument.type for argument in arguments if isinstance(argument, SSAValue)), f32)
    if name in (table := INTEGERS if isinstance(kind, IntegerType) else SCALARS):
        made = table[name](*(_value(block, argument, kind) for argument in arguments))
        block.add_op(made)
        return made.results[0]
    body = definition(name, arguments)
    if body is None:
        raise InterfaceError(f"{name} has no scalar form in MLIR")

    def build(term):
        return scalar(block, term[0], [build(part) for part in term[1:]]) if isinstance(term, tuple) else term

    return build(body)


def _value(block, argument, kind=f32):
    if isinstance(argument, SSAValue):
        return argument
    constant = arith.ConstantOp(IntegerAttr(int(argument), kind) if isinstance(kind, IntegerType) else FloatAttr(argument, kind))
    block.add_op(constant)
    return constant.result


def loop(add, inputs, maps, output, kinds, compute):
    """A ``linalg.generic``, which ``add`` puts into a program. ``compute(inside, arguments)`` returns the value of its result."""
    inside = Block(arg_types=[value.type.element_type for value in (*inputs, output)])
    inside.add_op(linalg.YieldOp(compute(inside, list(inside.args))))
    return add(linalg.GenericOp(inputs, [output], Region(inside), [AffineMapAttr(amap) for amap in maps],
                                [IteratorTypeAttr(kind) for kind in kinds], [output.type]))


def cast(block, value, element):
    """A scalar in another floating point format, or a wider integer, or an integer as a float."""
    if value.type == element:
        return value
    if isinstance(value.type, IntegerType):
        made = (arith.ExtSIOp if isinstance(element, IntegerType) else arith.SIToFPOp)(value, element)
    else:
        made = (arith.ExtFOp if element.bitwidth > value.type.bitwidth else arith.TruncFOp)(value, element)
    block.add_op(made)
    return made.results[0]


def to_int8(block, value):
    """Round a scalar in FP32 to the nearest int8, or to the even one of two."""
    value = scalar(block, "roundeven", [value])
    made = arith.FPToSIOp(scalar(block, "min", [scalar(block, "max", [value, -128.0]), 127.0]), i8)
    block.add_op(made)
    return made.results[0]


def _map(loops):
    return AffineMap.from_callable(lambda group, element: tuple((group, element)[loop] for loop in loops))


def body(step):
    """The body of the function of a step."""
    if isinstance(step, (Move, Pool, Product)):
        return step.body()
    takes, gives = step.types()
    block = Block(arg_types=takes)
    before, after = (ELEMENTS[element] for element in step.elements)
    names = list(step.computation[:-1] if step.reduces else step.computation)
    wide = i32 if isinstance(before, IntegerType) else f32
    parallel = [IteratorType.PARALLEL] * 2

    def add(op):
        block.add_op(op)
        return op.results[0]

    def empty(kind):
        return add(tensor.EmptyOp([], kind))

    def compute(inside, arguments):
        """The elementwise part, in FP32 or int32."""
        read, waiting = iter(arguments), []
        for operand in step.operands:
            waiting.append(float(operand) if is_number(operand) else cast(inside, next(read), wide))
        value = waiting.pop(0)
        for name in names:
            if name == "mul" and isinstance(value, SSAValue):
                value = cast(inside, value, f32)        # only a scale multiplies integers
            if name in SCALED:
                value = scalar(inside, SCALED[name], [value, waiting.pop(0)]) if waiting else value
                continue
            value = scalar(inside, name, [value, *(waiting.pop(0) for _ in COMPUTATIONS[name].operands[1:])])
        return value

    def narrow(inside, value):
        if after == i8:
            return to_int8(inside, value)
        if limit := LARGEST.get(step.elements[1]) if step.elements[0] != step.elements[1] else None:
            value = scalar(inside, "min", [scalar(inside, "max", [value, -limit]), limit])
        return cast(inside, value, after)

    maps = [_map(loops) for loops in step.arguments]
    results = []
    if not step.reduces:
        results = [loop(add, block.args, [*maps, _map(WHOLE)], empty(gives[0]), parallel,
                        lambda inside, arguments: narrow(inside, compute(inside, arguments[:-1])))]
    else:
        value, = block.args if not names else [loop(
            add, block.args, [*maps, _map(WHOLE)], empty(TensorType(f32, step.sizes)), parallel,
            lambda inside, arguments: compute(inside, arguments[:-1]))]
        if step.keeps:
            results.append(loop(add, [value], [_map(WHOLE)] * 2, empty(gives[0]), parallel,
                                lambda inside, arguments: narrow(inside, arguments[0])))
        combine, start = COMBINE[step.computation[-1]]
        kept = ELEMENT if step.leading else GROUP
        total = TensorType(f32, gives[-1].get_shape())
        filled = add(linalg.FillOp([_value(block, start)], [empty(total)], [total]))
        kinds = [IteratorType.REDUCTION if axis not in kept else IteratorType.PARALLEL for axis in WHOLE]
        reduced = loop(add, [value], [_map(WHOLE), _map(kept)], filled, kinds, lambda inside, arguments: scalar(
            inside, combine, [arguments[1], cast(inside, arguments[0], f32)]))
        results.append(loop(add, [reduced], [AffineMap.identity(1)] * 2, empty(gives[-1]), parallel[:1],
                            lambda inside, arguments: cast(inside, arguments[0], after)))
    block.add_op(func.ReturnOp(*results))
    return block


@lru_cache(maxsize=None)
def written(offer):
    """Does an operation of the ISA (:class:`merlin.contracts.isa.realize.Offer`) have a body here?"""
    whole, constants = offer.operands[0][1], dict(offer.constants)
    loops = {whole: WHOLE, whole[:1]: GROUP, whole[1:]: ELEMENT, (): 1.0}
    try:
        operands = tuple(constants.get(place, loops[index]) for place, (_, index) in enumerate(offer.operands))
        body(Step(offer.operation, offer.kinds, operands, 2, 2, offer.elements, offer.leading, len(offer.results) > 1))
    except (InterfaceError, KeyError, RecursionError):      # the definitions of div and reciprocal need each other
        return False
    return True


def attributes(step):
    if isinstance(step, (Move, Pool, Product)):
        return {"kind": StringAttr(KIND), **step.attributes()}
    operands = [FloatAttr(operand, f32) if is_number(operand) else StringAttr(NAMES[operand]) for operand in step.operands]
    return {"kind": StringAttr(KIND), "mapping": StringAttr(step.operation),
            "computation": ArrayAttr([StringAttr(name) for name in step.computation]), "operands": ArrayAttr(operands),
            **({"reduces": StringAttr(NAMES[GROUP if step.leading else ELEMENT])} if step.reduces else {})}


def step_of(block, placed):
    """The step of a placed function. Its attributes describe the step, and its body has to compute exactly that."""
    try:
        moves = placed["computation"].data[0].data in (TRANSPOSE, SLICE, INSERT)
        read = move_of if moves else pool_of if "window" in placed else product_of if "transposed" in placed else _step_of
        step = read(block, placed)
        same = ir.same_typed_graph(body(step), _plain(block))
    except (KeyError, AttributeError, IndexError, ValueError, TypeError) as error:
        raise InterfaceError(f"a placed operation is not described completely: {error!r}") from error
    if not same:
        raise InterfaceError(f"the body of a placed operation does not compute {' '.join(step.computation)}")
    return step


def _step_of(block, placed):
    loops = {name: loops for loops, name in NAMES.items()}
    names = tuple(name.data for name in placed["computation"])
    operands = tuple(operand.value.data if isinstance(operand, FloatAttr) else loops[operand.data] for operand in placed["operands"])
    reduces = COMPUTATIONS[names[-1]].group == REDUCTION
    leading = reduces and loops[placed["reduces"].data] == GROUP
    results = [value.type for value in block.last_op.operands]
    shapes = [*zip([operand for operand in operands if not is_number(operand)], (value.type for value in block.args), strict=True),
              (WHOLE if not reduces or len(results) == 2 else ELEMENT if leading else GROUP, results[0])]
    sizes = dict(pair for own, kind in shapes for pair in zip(own, kind.get_shape(), strict=True))
    return Step(placed["mapping"].data, names, operands, sizes[0], sizes[1],
                (str(block.args[0].type.element_type), str(results[0].element_type)), leading, reduces and len(results) == 2)


def check(step, device):
    """Does an operation of this device (:class:`merlin.contracts.isa.realize.Device`) do this step?"""
    if isinstance(step, Pool):
        if not any((offer.operation, offer.kind, offer.element) == (step.operation, *step.computation, step.element)
                   and offer.fits(step.window, step.strides) for offer in device.windows):
            raise InterfaceError(f"the design has no operation {step.operation} that pools with this window")
        return
    if isinstance(step, Move):
        if not any((offer.operation, offer.element) == (step.operation, step.element) and step.kind in offer.kinds for offer in device.moves):
            raise InterfaceError(f"the design has no operation {step.operation} that does this movement of {step.element}")
        return
    if isinstance(step, Product):
        if not any((offer.operation, offer.element, offer.result) == (step.operation, *step.elements)
                   and step.transposed in offer.layouts for offer in device.products):
            raise InterfaceError(f"the design has no array that multiplies these matrices of {step.elements[0]}")
        return
    offers = (*device.offers, *(offer.unscaled() for offer in device.offers if offer.scale))
    offer = next((offer for offer in offers if (offer.operation, offer.kinds, offer.elements) == (
        step.operation, step.computation, step.elements)), None)
    if offer is None or len(offer.results) != 1 + step.keeps:
        raise InterfaceError(f"the design has no operation {step.operation} that computes {' '.join(step.computation)}")
    if step.reduces and offer.leading != step.leading or any(step.operands[place] != value for place, value in offer.constants) or (
            offer.scale is not None and len(step.operands) > offer.scale[0] and not offer.holds(step.operands[offer.scale[0]])):
        raise InterfaceError(f"{step.operation} does not compute this step")


def _plain(block):
    """A copy without the attributes that say where an operation came from."""
    copy = Block(arg_types=block.arg_types)
    values = dict(zip(block.args, copy.args, strict=True))
    copy.add_ops([op.clone(values) for op in block.ops])
    for op in copy.walk():
        op.attributes = {key: value for key, value in op.attributes.items() if not key.startswith("prov.")}
    return copy
