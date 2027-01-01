"""Ordered row arithmetic. Each assignment is a distinct instruction and rounding point."""

from dataclasses import dataclass

from ..programming import RowProgram, RowValue


def phase(r: RowProgram, x: RowValue, frequencies: RowValue) -> None:
    r.angle = x * frequencies


def residual_add(r: RowProgram, x: RowValue, residual: RowValue) -> None:
    r.out = x + residual


@dataclass(frozen=True, kw_only=True)
class ClampedExp:
    """Clamp the exponential input from below. All constants are encoded lane values."""

    floor: int
    zero: int
    one: int
    max_identity: int

    def sigmoid(self, r: RowProgram, x: RowValue) -> None:
        r.negative = self.zero - x
        r.clamped = r.negative.maximum(self.floor)
        r.exp = r.clamped.exp()
        r.denominator = self.one + r.exp
        r.gate = r.denominator.reciprocal()

    def silu(self, r: RowProgram, x: RowValue) -> None:
        self.sigmoid(r, x)
        r.out = x * r.gate

    def softmax(self, r: RowProgram, x: RowValue) -> None:
        r.peak = x.row_max(self.max_identity)
        r.shifted = x - r.peak
        r.clamped = r.shifted.maximum(self.floor)
        r.exp = r.clamped.exp()
        r.sum = r.exp.row_sum(self.zero)
        r.scale = r.sum.reciprocal()
        r.out = r.exp * r.scale


@dataclass(frozen=True, kw_only=True)
class TanhGELU:
    """x * (half * (1 + tanh(scale * (x + cubic * x**3))))."""

    cubic: int
    scale: int
    one: int
    half: int

    def gelu_tanh(self, r: RowProgram, x: RowValue) -> None:
        r.square = x * x
        r.cube = r.square * x
        r.cubic = r.cube * self.cubic
        r.sum = x + r.cubic
        r.scaled = r.sum * self.scale
        r.tanh = r.scaled.tanh()
        r.shifted = r.tanh + self.one
        r.gate = r.shifted * self.half
        r.out = x * r.gate


@dataclass(frozen=True)
class Normalization:
    """Compute a mean square, add epsilon, then take the reciprocal of the root."""

    zero: int

    def inverse_std(self, r: RowProgram, squares: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.total = squares.row_sum(self.zero)
        r.variance = r.total * inv_n
        r.adjusted = r.variance + epsilon
        r.root = r.adjusted.sqrt()
        r.scale = r.root.reciprocal()

    def rms_norm(self, r: RowProgram, x: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.squares = x.square()
        self.inverse_std(r, r.squares, inv_n, epsilon)
        r.out = x * r.scale

    def layer_norm(self, r: RowProgram, x: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.sum = x.row_sum(self.zero)
        r.mean = r.sum * inv_n
        r.centered = x - r.mean
        r.squares = r.centered * r.centered
        self.inverse_std(r, r.squares, inv_n, epsilon)
        r.out = r.centered * r.scale
