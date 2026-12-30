"""The same word expression drives register execution and checked scalar IR."""

from itertools import product

import pytest
from xdsl.dialects.builtin import IntegerType

from merlin.compiler.interface.functions import _lower
from merlin.contracts.numerics.arithmetic import ScalarEvaluator, scalar
from merlin.contracts.numerics.words import Extend, Saturating, WordOp


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("operation", WordOp)
def test_unsigned_word_arguments_and_narrowing(bits, operation):
    expression = operation.equation(bits)
    word = IntegerType(bits)
    _lower(expression, word, word, reduced=False).verify()
    reference = ScalarEvaluator(expression)
    half = 1 << (bits - 1)
    values = (0, 1, bits - 1, bits, bits + 1, half - 1, half, half + 1, 2 * half - 1)
    for a, b in product(values, repeat=2):
        assert operation.evaluate(a, b, bits) == reference(a, b)


@pytest.mark.parametrize("shift", ["<<", ">>"])
def test_only_bounded_dynamic_shifts_are_executable(shift):
    for amount in ("n", "n & 64", "n & -1", "(n & 63) + 1", "n | 31"):
        with pytest.raises(ValueError, match="scalar shift"):
            scalar("shift", (("n", 32, False),), (32, False), f"1 {shift} ({amount})")


@pytest.mark.parametrize("bits", [8, 16, 32, 64])
@pytest.mark.parametrize("operation", [WordOp.ADD, WordOp.SUB])
@pytest.mark.parametrize("signed", [True, False])
def test_saturation_data_and_sticky_event(bits, operation, signed):
    op = Saturating(operation, signed)
    limit = 1 << bits
    low = -(limit // 2) if signed else 0
    high = low + limit - 1
    traced = ScalarEvaluator(op.equation(bits)) if bits <= 32 else None
    for x, y in product((low, low + 1, -1 if signed else 2, 0, 1, high - 1, high), repeat=2):
        total = x + y if operation == WordOp.ADD else x - y
        expected = min(max(total, low), high) % limit
        assert op.evaluate(x, y, bits) == (expected, not low <= total <= high)
        if traced:
            assert traced(x % limit, y % limit) == expected


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("factor", [2, 4, 8])
def test_widen_both_sides_of_sign_boundary(signed, factor):
    op = Extend(factor, signed)
    bits = factor * 8
    traced = ScalarEvaluator(op.equation(bits)) if bits <= 32 else None
    for x in range(256):
        expected = int.from_bytes(bytes([x]), "little", signed=signed) % (1 << bits)
        assert op.evaluate(x, bits) == expected
        if traced:
            assert traced(x) == expected
    with pytest.raises(ValueError, match="at least"):
        op.evaluate(1, bits // 2)


def test_widen_and_clamp_require_explicit_formats():
    with pytest.raises(ValueError):
        Extend(3, signed=True)
    with pytest.raises(ValueError):
        Saturating(WordOp.MUL, signed=False)
