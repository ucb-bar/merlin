"""Typed signed reductions. Capture the equation once for both evaluation and export."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from inspect import Parameter, signature
from typing import Any, Protocol, overload

from ..indexed import Axis, Equation, lane_arithmetic, signed_extrema
from ..views import Numerics, requirements
from . import numerical_contract
from .arithmetic import ScalarEvaluator, signed, signed_bounds
from .quantizer import SymmetricQuantization
from .readout import INTEGER_SHIFTS, RECTIFIED, SCALED, WRAPPED


@dataclass(frozen=True, eq=False)
class _Term:
    node: list

    def __add__(self, other):
        return _Term(["addi", self.node, other.node])

    def __mul__(self, other):
        return _Term(["muli", self.node, other.node])

    def __bool__(self):
        raise ValueError("scalar equations cannot branch on symbolic values")

    def __eq__(self, other):
        raise ValueError("scalar equations require explicit comparison semantics")


@dataclass(frozen=True)
class _Result:
    value: _Term
    bits: int


@dataclass(frozen=True)
class Int:
    """A signed integer port. Casting the result fixes the wrap boundary."""
    bits: int

    def __post_init__(self) -> None:
        signed(self.bits)

    @overload
    def __call__(self, value: int) -> int: ...

    @overload
    def __call__(self, value: _Term) -> _Result: ...

    def __call__(self, value: int | _Term) -> int | _Result:
        if isinstance(value, _Term):
            return _Result(value, self.bits)
        sign = 1 << (self.bits - 1)
        return (value + sign) % (2 * sign) - sign


@dataclass(frozen=True)
class Wrap:
    """Low bits of each independent sum, difference and product."""

    signed_minmax: bool = False

    def on(self, axis: Axis, element: Int) -> tuple[Equation, ...]:
        dtype = f"int{element.bits}"
        equations = lane_arithmetic(axis, dtype, policy="wrap")
        return equations + signed_extrema(axis, dtype) if self.signed_minmax else equations


class VectorMath:
    """Each active element uses the selected width."""

    elements: tuple[Int, ...]
    integer: Wrap

    @classmethod
    def lanes(cls, vl: int, sew: int) -> tuple[Equation, ...]:
        element = Int(sew)
        if element not in cls.elements:
            raise ValueError("unsupported vector element width")
        return cls.integer.on(Axis("lane", vl), element)

    @classmethod
    def formats(cls) -> dict[str, dict]:
        return {f"int{t.bits}": signed(t.bits) for t in cls.elements}


@dataclass(frozen=True)
class ThreadMath:
    """Independent integer lanes. Each result wraps to the declared word by default."""

    word: Int
    integer: Wrap = Wrap()

    def __post_init__(self) -> None:
        if not isinstance(self.word, Int) or not isinstance(self.integer, Wrap):
            raise TypeError("expected an integer thread word and wrapping policy")

    def threads(self, count: int) -> tuple[Equation, ...]:
        return self.integer.on(Axis("thread", count), self.word)

    def formats(self) -> dict[str, dict]:
        return {f"int{self.word.bits}": signed(self.word.bits)}


class _EquationBody(Protocol):
    """A named function whose argument names become ports in the contract."""
    __name__: str

    def __call__(self, *args: Any, **kwargs: Any) -> int: ...


@overload
def equation(function: Int, *inputs: Int) -> Callable[[_EquationBody], ScalarEvaluator]: ...


@overload
def equation(function: _EquationBody) -> ScalarEvaluator: ...


def equation(function: _EquationBody | Int, *inputs: Int) -> ScalarEvaluator | Callable[[_EquationBody], ScalarEvaluator]:
    """Declare signed ports explicitly or take their widths from annotations."""
    if isinstance(function, Int):
        formats = (function, *inputs)
        return lambda body: _trace(body, formats)
    if inputs:
        raise TypeError("expected signed input formats")
    return _trace(function, ())


def _trace(function: _EquationBody, inputs: tuple[Int, ...]) -> ScalarEvaluator:
    ports = signature(function)
    if inputs and (len(inputs) != len(ports.parameters) or not all(isinstance(f, Int) for f in inputs)):
        raise ValueError("supply one signed format per argument")

    def width(annotation):
        from typing import Annotated, get_args, get_origin

        if get_origin(annotation) is Annotated:
            base, *metadata = get_args(annotation)
            if base is not int or len(metadata) != 1:
                raise TypeError("signed ports require Annotated[int, width]")
            annotation, = metadata
        if type(annotation) is not int or not 1 <= annotation <= 32:
            raise ValueError(f"{function.__name__} expects explicit signed widths from 1 through 32")
        return annotation

    args = []
    for index, p in enumerate(ports.parameters.values()):
        if p.kind != Parameter.POSITIONAL_OR_KEYWORD or p.default is not Parameter.empty:
            raise ValueError("a scalar port requires a name and width, without a default")
        bits = width(inputs[index].bits if inputs else p.annotation)
        args.append([p.name, bits, True])
    value: object = function(*(_Term(["arg", name]) for name, _, _ in args))
    if inputs:
        if not isinstance(value, _Result):
            raise TypeError("explicit signed ports require a result cast")
        result = [width(value.bits), True]
        value = value.value
    else:
        result = [width(ports.return_annotation), True]
    if not isinstance(value, _Term):
        raise TypeError("a scalar equation must return an expression over its ports")
    record = dict(name=function.__name__, arguments=args, result=result, expression=value.node)
    return ScalarEvaluator(record)


@dataclass(frozen=True)
class SerialDot(ABC):
    """Evaluate one MAC per lane in order, including every intermediate rounding boundary."""
    lanes: int

    def __post_init__(self):
        if type(self.lanes) is not int or self.lanes <= 0:
            raise ValueError("a dot product needs a positive lane count")

    @abstractmethod
    def mac(self, a, b, previous):
        """Apply one step with the arithmetic declared by the target."""

    def dot(self, a, b, seed=0):
        if len(a) != self.lanes or len(b) != self.lanes:
            raise ValueError(f"both operands must have {self.lanes} lanes")
        for lhs, rhs in zip(a, b):
            seed = self.mac(lhs, rhs, seed)
        return seed


class Readout(Enum):
    RAW = ()
    SHIFT_EVEN = tuple(INTEGER_SHIFTS[0])
    SHIFT_HALF_UP = tuple(INTEGER_SHIFTS[1])
    SCALED_F32 = tuple(SCALED)
    WRAPPED = tuple(WRAPPED)
    RECTIFIED = tuple(RECTIFIED)

    def record(self):
        output = "result" if self in (Readout.RAW, Readout.RECTIFIED) else "operand"
        return dict(input="accumulator", output=output, steps=list(self.value))


def signed_reduction(*, target: str, name: str, mac: ScalarEvaluator, add: ScalarEvaluator, readout: ScalarEvaluator, exits: dict, elementwise: dict, unresolved: tuple[str, ...],
                     quantization: SymmetricQuantization, shift_when: str | None = None) -> Numerics:
    """Derive formats from function signatures and check the recurrence at both widths."""
    functions = {role: fn.record() for role, fn in (("mac", mac), ("add", add), ("readout", readout))}
    for role, fn in functions.items():
        fn["name"] = role
    for role, count in (("mac", 3), ("add", 2), ("readout", 1)):
        if len(functions[role]["arguments"]) != count:
            raise ValueError(f"{role} requires {count} ports")
    operand = functions["mac"]["arguments"][0][1]
    partial = functions["mac"]["result"][0]
    acc = functions["add"]["result"][0]
    ports = {"mac": [operand, operand, partial], "add": [acc, acc], "readout": [acc]}
    for role, fn in functions.items():
        if [arg[1] for arg in fn["arguments"]] != ports[role]:
            raise ValueError(f"{role} port widths disagree with the reduction")
    if functions["readout"]["result"] != [acc, True] or partial > acc:
        raise ValueError("partial sum must fit the accumulator and raw readout must preserve its width")
    formats = dict(
        operand=signed(operand), partial_sum=signed(partial), accumulator=signed(acc), result=signed(acc)
    )
    rule: dict[str, str | None] = {role: role for role in (*formats, *functions)}
    rule["unsupported"] = None
    modes = set(exits.values())
    rounding: dict[str, object] = {}
    if Readout.SCALED_F32 in modes:
        rounding.update(acc_scale_rounding="half_even", narrowing="saturate_to_declared_dtype")
    if Readout.SHIFT_HALF_UP in modes:
        rounding.update(requant_rounding="half_up", shift="operation_parameter")
    if Readout.SHIFT_EVEN in modes:
        rounding.update(hardware_integer_shift_rounding="rne", shift="operation_parameter")
    if shift_when:
        if Readout.SHIFT_EVEN not in modes:
            raise ValueError("conditional cell shifts require an integer ties-to-even exit")
        rounding["output_stationary"] = dict(shift_when=shift_when, saturate_to_signed_bits=partial)
    policy = dict(
        model=dict(engine="integer_reference"),
        quantization=quantization.record(),
        operand_dtype=f"int{operand}",
        accumulator_dtype=f"i{acc}",
        readout_dtype=f"i{acc}",
        subnormal_operand_flush=False,
        internal_arithmetic=dict(
            signed_operand_bits=operand,
            mac_result_bits=partial,
            mac_result_overflow=f"wrap_to_{partial}_bits",
            full_operation_overflow_policy="bounded_exact_requires_each_partial_sum",
        ),
        readout=rounding,
        overflow="wrap_internal_mac",
    )
    return numerical_contract(
        target=target,
        formats=formats,
        functions=functions,
        reductions={name: rule},
        policy=policy,
        readouts={key: mode.record() for key, mode in exits.items()},
        elementwise={
            key: dict(format="operand", rounding="exact", operations=[op]) for key, op in elementwise.items()
        },
        regression=dict(
            integer="exact", default_layer_atol=0, default_layer_rtol=0, default_quality_regression=0
        ),
        unresolved=requirements(unresolved),
    )


def shift_even(value: int, shift: int) -> int:
    """Integer division by a power of two, including negative halfway cases."""
    kept, remainder = divmod(value, 1 << shift)
    twice = remainder * 2
    return kept + int(twice > 1 << shift or (twice == 1 << shift and kept % 2))


def saturate(value: int, bits: int) -> int:
    low, high = signed_bounds(bits)
    return max(low, min(value, high))


def scale_binary32(value: int, bits: int, output_bits: int) -> int:
    """Bit-level oracle for conversion, multiplication, RNE and signed saturation.

    Do both significand roundings before rounding to an integer. The last rounding
    makes subnormal products zero. A NaN converts to the positive signed limit.
    """
    low, high = signed_bounds(output_bits)
    exponent = (bits >> 23) & 255
    fraction = bits & 0x7FFFFF
    negative = (value < 0) != (bits >> 31 != 0)
    if exponent == 255:
        if fraction or value == 0:
            return high
        return low if negative else high
    if value == 0 or (exponent == 0 and fraction == 0):
        return 0

    magnitude = abs(value)
    integer_shift = max(0, magnitude.bit_length() - 24)
    integer_sig = shift_even(magnitude, integer_shift)
    scale_sig = fraction + (0x800000 if exponent else 0)
    product = integer_sig * scale_sig
    product_shift = max(0, product.bit_length() - 24)
    product_sig = shift_even(product, product_shift)
    power = integer_shift + max(exponent, 1) - 150 + product_shift
    if power >= output_bits - 1:
        return low if negative else high
    rounded = product_sig << power if power >= 0 else shift_even(product_sig, -power)
    return saturate(-rounded if negative else rounded, output_bits)
