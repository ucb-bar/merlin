"""Ordered row arithmetic. Each assignment is a distinct instruction and rounding point."""

from dataclasses import dataclass

from ..programming import RowProgram, RowValue


def phase(r: RowProgram, x: RowValue, frequencies: RowValue) -> None:
    r.angle = r.mul(x, frequencies)


def residual_add(r: RowProgram, x: RowValue, residual: RowValue) -> None:
    r.out = r.add(x, residual)


@dataclass(frozen=True, kw_only=True)
class ClampedExp:
    """Clamp the exponential input from below. All constants are encoded lane values."""

    floor: int
    zero: int
    one: int
    max_identity: int

    def sigmoid(self, r: RowProgram, x: RowValue) -> None:
        r.negative = r.sub(self.zero, x)
        r.clamped = r.maximum(r.negative, self.floor)
        r.exp = r.exponential(r.clamped)
        r.denominator = r.add(self.one, r.exp)
        r.gate = r.recip(r.denominator)

    def silu(self, r: RowProgram, x: RowValue) -> None:
        self.sigmoid(r, x)
        r.out = r.mul(x, r.gate)

    def softmax(self, r: RowProgram, x: RowValue) -> None:
        r.peak = r.reduce_max(x, self.max_identity)
        r.shifted = r.sub(x, r.peak)
        r.clamped = r.maximum(r.shifted, self.floor)
        r.exp = r.exponential(r.clamped)
        r.sum = r.reduce_sum(r.exp, self.zero)
        r.scale = r.recip(r.sum)
        r.out = r.mul(r.exp, r.scale)


@dataclass(frozen=True, kw_only=True)
class TanhGELU:
    """x * (half * (1 + tanh(scale * (x + cubic * x**3))))."""

    cubic: int
    scale: int
    one: int
    half: int

    def gelu_tanh(self, r: RowProgram, x: RowValue) -> None:
        r.square = r.mul(x, x)
        r.cube = r.mul(r.square, x)
        r.cubic = r.mul(r.cube, self.cubic)
        r.sum = r.add(x, r.cubic)
        r.scaled = r.mul(r.sum, self.scale)
        r.tanh = r.tanh_op(r.scaled)
        r.shifted = r.add(r.tanh, self.one)
        r.gate = r.mul(r.shifted, self.half)
        r.out = r.mul(x, r.gate)


@dataclass(frozen=True)
class Normalization:
    """Compute a mean square, add epsilon, then take the reciprocal of the root."""

    zero: int

    def inverse_std(self, r: RowProgram, squares: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.total = r.reduce_sum(squares, self.zero)
        r.variance = r.mul(r.total, inv_n)
        r.adjusted = r.add(r.variance, epsilon)
        r.root = r.sqrt(r.adjusted)
        r.scale = r.recip(r.root)

    def rms_norm(self, r: RowProgram, x: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.squares = r.square_op(x)
        self.inverse_std(r, r.squares, inv_n, epsilon)
        r.out = r.mul(x, r.scale)

    def layer_norm(self, r: RowProgram, x: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.sum = r.reduce_sum(x, self.zero)
        r.mean = r.mul(r.sum, inv_n)
        r.centered = r.sub(x, r.mean)
        r.squares = r.mul(r.centered, r.centered)
        self.inverse_std(r, r.squares, inv_n, epsilon)
        r.out = r.mul(r.centered, r.scale)
