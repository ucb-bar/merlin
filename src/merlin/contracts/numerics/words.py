"""One definition for integer operations on scalar registers and parallel lanes."""

from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TypeVar

from ..formulas import Formula, maximum, minimum, select
from .arithmetic import ScalarFunction, scalar

Value = TypeVar("Value", int, Formula)


class WordOp(StrEnum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    AND = auto()
    OR = auto()
    XOR = auto()
    SLL = auto()
    SRL = auto()
    SRA = auto()
    SLT = auto()
    SLTU = auto()
    MIN = auto()
    MAX = auto()
    MINU = auto()
    MAXU = auto()

    @property
    def indexed(self) -> str | None:
        """Only exact same-width signed counterparts have an indexed interpretation."""
        match self:
            case WordOp.ADD | WordOp.SUB | WordOp.MUL:
                return self.value
            case WordOp.MIN:
                return "minimum"
            case WordOp.MAX:
                return "maximum"
            case _:
                return None

    def expression(self, x: Value, y: Value, bits: int) -> Value:
        """Arguments are unsigned bit patterns. The caller narrows the result."""
        sign = 1 << (bits - 1)
        match self:
            case WordOp.ADD:
                return x + y
            case WordOp.SUB:
                return x - y
            case WordOp.MUL:
                return x * y
            case WordOp.AND:
                return x & y
            case WordOp.OR:
                return x | y
            case WordOp.XOR:
                return x ^ y
            case WordOp.SLL:
                return x << (y & (bits - 1))
            case WordOp.SRL:
                return x >> (y & (bits - 1))
            case WordOp.SRA:
                return ((x ^ sign) - sign) >> (y & (bits - 1))
            case WordOp.SLT:
                return (x ^ sign) < (y ^ sign)
            case WordOp.SLTU:
                return x < y
            case WordOp.MIN | WordOp.MAX | WordOp.MINU | WordOp.MAXU:
                bias = sign if self in (WordOp.MIN, WordOp.MAX) else 0
                lower = (x ^ bias) < (y ^ bias)
                a, b = (x, y) if self in (WordOp.MIN, WordOp.MINU) else (y, x)
                if isinstance(lower, Formula):
                    return select(lower, a, b)
                return a if lower else b

    def evaluate(self, x: int, y: int, bits: int) -> int:
        if bits not in (8, 16, 32, 64):
            raise ValueError("expected a power-of-two word width from 8 to 64")
        mask = (1 << bits) - 1
        return self.expression(x & mask, y & mask, bits) & mask

    def equation(self, bits: int) -> ScalarFunction:
        """Trace the expression to the scalar IR, whose ports have at most 32 bits."""
        if bits not in (8, 16, 32):
            raise ValueError("expected 8, 16 or 32-bit lane operands")
        body = self.expression(Formula.symbol("x"), Formula.symbol("y"), bits)
        return scalar(self.value, (("x", bits, False), ("y", bits, False)), (bits, False), body.node)


WORD_OPS = {op.value: op for op in WordOp}


@dataclass(frozen=True)
class Saturating:
    """Apply arithmetic to signed or unsigned words, then clamp and report clipping."""

    operation: WordOp
    signed: bool

    def __post_init__(self) -> None:
        if (not isinstance(self.operation, WordOp) or self.operation not in (WordOp.ADD, WordOp.SUB)
                or type(self.signed) is not bool):
            raise ValueError("expected saturating addition or subtraction with explicit signedness")

    def _clamp(self, x: Value, y: Value, bits: int) -> tuple[Value, Value]:
        bias = 1 << (bits - 1) if self.signed else 0
        low, high = -bias, (1 << bits) - bias - 1
        raw = self.operation.expression((x ^ bias) - bias, (y ^ bias) - bias, bits)
        if isinstance(raw, Formula):
            return raw, minimum(high, maximum(low, raw))
        return raw, min(high, max(low, raw))

    def evaluate(self, x: int, y: int, bits: int) -> tuple[int, bool]:
        if bits not in (8, 16, 32, 64):
            raise ValueError("expected 8, 16, 32 or 64-bit operands")
        mask = (1 << bits) - 1
        raw, clipped = self._clamp(x & mask, y & mask, bits)
        return clipped & mask, raw != clipped

    def equation(self, bits: int) -> ScalarFunction:
        if bits not in (8, 16, 32):
            raise ValueError("expected 8, 16 or 32-bit lane operands")
        _, body = self._clamp(Formula.symbol("x"), Formula.symbol("y"), bits)
        return scalar("saturate", (("x", bits, False), ("y", bits, False)), (bits, False), body.node)


@dataclass(frozen=True)
class Extend:
    """Widen each element by an exact ratio, preserving the signed or unsigned value."""

    factor: int
    signed: bool

    def __post_init__(self) -> None:
        if type(self.factor) is not int or self.factor not in (2, 4, 8) or type(self.signed) is not bool:
            raise ValueError("expected a widening ratio of 2, 4 or 8 and explicit signedness")

    def _input_bits(self, bits: int) -> int:
        if bits not in (16, 32, 64) or bits // self.factor < 8:
            raise ValueError("widening needs an input of at least one byte")
        return bits // self.factor

    def _extend(self, value: Value, bits: int) -> Value:
        bias = 1 << (self._input_bits(bits) - 1) if self.signed else 0
        return (value ^ bias) - bias

    def evaluate(self, x: int, bits: int) -> int:
        low = x & ((1 << self._input_bits(bits)) - 1)
        return self._extend(low, bits) & ((1 << bits) - 1)

    def equation(self, bits: int) -> ScalarFunction:
        body = self._extend(Formula.symbol("x"), bits)
        return scalar("extend", (("x", self._input_bits(bits), False),), (bits, False), body.node)
