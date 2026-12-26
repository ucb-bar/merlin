"""One description for every number format a tensor can have.

A :class:`DataFormat` is an element type, plus any block scales and at most one codebook:

``element``
    How one number is encoded: a :class:`FloatType` (sign, exponent and mantissa widths) or an :class:`IntegerType`.
``scales``
    Factors shared by blocks of elements. A block gives a size per axis, so the same record states one scale per
    tensor, per channel, per group of 32, or several levels of these.
``codebook``
    Stored elements are indices into a small table of ``element`` values.

An axis is a tensor dimension (``-1``), or a name (``"block"``) that each operation binds to an index of its operand. How
a memory packs the bits is not part of a format.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import inf, isinf, isnan, nan


def _positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label}: expected a positive integer")


def _round_even(value: Fraction) -> int:
    return round(value)  # Fraction rounds halves to even


# How a floating type uses its non-finite codes. The names follow LLVM's fltNonfiniteBehavior and fltNanEncoding.
SPECIALS = {
    "ieee": "",         # the top exponent holds infinities and NaNs
    "nan_only": "FN",   # the all-ones code is NaN and there is no infinity
    "finite": "FN",     # every code is a finite number
    "negative_zero_nan": "FNUZ",  # the code of negative zero is NaN and there is no infinity
}


@dataclass(frozen=True)
class FloatType:
    """A binary floating-point encoding: sign, exponent, then mantissa bits."""
    exponent_bits: int
    mantissa_bits: int
    bias: int | None = None
    signed: bool = True
    specials: str = "ieee"
    # Exponent field zero holds zero and the subnormals. Without it, zero is an ordinary exponent, as in E8M0.
    zero: bool = True

    def __post_init__(self):
        _positive(self.exponent_bits, "exponent bits")
        if type(self.mantissa_bits) is not int or self.mantissa_bits < 0:
            raise ValueError("mantissa bits: expected a nonnegative integer")
        if self.specials not in SPECIALS or (self.specials == "negative_zero_nan" and not self.signed):
            raise ValueError(f"unknown use of special codes {self.specials!r}")
        if self.specials == "ieee" and not self.mantissa_bits:
            raise ValueError("an IEEE type needs a mantissa bit to tell infinity from NaN")
        if self.bias is None:
            object.__setattr__(self, "bias", self.standard_bias)
        if type(self.bias) is not int or type(self.signed) is not bool or type(self.zero) is not bool:
            raise ValueError("invalid floating-point type")

    @property
    def standard_bias(self):
        return (1 << (self.exponent_bits - 1)) - (self.specials != "negative_zero_nan")

    @property
    def bits(self):
        return self.signed + self.exponent_bits + self.mantissa_bits

    @property
    def mlir(self):
        """The builtin MLIR type name of this encoding, such as f8E4M3FN or bf16."""
        if self.signed and self.specials == "ieee" and self.zero and self.bias == self.standard_bias:
            if builtin := {(8, 7): "bf16", (5, 10): "f16", (8, 10): "tf32", (8, 23): "f32",
                           (11, 52): "f64"}.get((self.exponent_bits, self.mantissa_bits)):
                return builtin
        return (f"f{self.bits}E{self.exponent_bits}M{self.mantissa_bits}"
                + ("" if self.bias == self.standard_bias else f"B{self.bias}")
                + SPECIALS[self.specials] + ("" if self.signed else "U"))

    @property
    def _finite_codes(self):
        """The number of finite magnitudes, which are the codes from zero up."""
        magnitudes = 1 << (self.exponent_bits + self.mantissa_bits)
        return {"ieee": magnitudes - (1 << self.mantissa_bits), "nan_only": magnitudes - 1}.get(
            self.specials, magnitudes)

    @property
    def max(self):
        return self.decode(self._finite_codes - 1)

    @property
    def min_normal(self):
        return self.decode(1 << self.mantissa_bits if self.zero else 0)

    @property
    def min_positive(self):
        return self.decode(1 if self.zero else 0)

    def _magnitude(self, code):
        exponent, mantissa = code >> self.mantissa_bits, code & ((1 << self.mantissa_bits) - 1)
        if exponent or not self.zero:
            mantissa |= 1 << self.mantissa_bits
        else:
            exponent = 1
        return Fraction(mantissa) * Fraction(2) ** (exponent - self.bias - self.mantissa_bits)

    def decode(self, code):
        """The value of one code, as a Python float (exact up to f64)."""
        if type(code) is not int or not 0 <= code < 1 << self.bits:
            raise ValueError(f"expected a {self.bits}-bit code")
        sign = code >> (self.bits - 1) if self.signed else 0
        magnitude = code & ((1 << (self.exponent_bits + self.mantissa_bits)) - 1)
        if self.specials == "negative_zero_nan" and sign and not magnitude:
            return nan
        if magnitude >= self._finite_codes:
            infinite = self.specials == "ieee" and magnitude == self._finite_codes
            return (-inf if sign else inf) if infinite else nan
        value = float(self._magnitude(magnitude))
        return -value if sign else value

    def encode(self, value, *, saturate=True):
        """The nearest code, ties to even. Values beyond the largest finite one saturate, or become special."""
        sign = 1 if str(float(value)).startswith("-") else 0
        if isnan(value):
            if self.specials == "finite":
                raise ValueError(f"{self.mlir} has no NaN")
            if self.specials == "negative_zero_nan":
                return 1 << (self.bits - 1)
            return self._finite_codes + (self.specials == "ieee" and 1 << (self.mantissa_bits - 1))
        if sign and not self.signed:
            raise ValueError(f"{self.mlir} has no negative values")
        limit = self._finite_codes - 1
        code = limit + 1 if isinf(value) else self._nearest(abs(Fraction(value)))
        if code > limit:
            if not saturate and self.specials == "finite":
                raise ValueError(f"{value} is outside {self.mlir}")
            code = limit if saturate else self._finite_codes
            if not saturate and self.specials == "negative_zero_nan":
                return 1 << (self.bits - 1)
        if not code and self.specials == "negative_zero_nan":
            sign = 0
        return sign << (self.bits - 1) | code

    def _nearest(self, value: Fraction):
        """The code whose magnitude is nearest, which may lie beyond the finite range."""
        if not value:
            if not self.zero:
                raise ValueError(f"{self.mlir} has no zero")
            return 0
        exponent = value.numerator.bit_length() - value.denominator.bit_length()
        exponent -= value < Fraction(2) ** exponent
        lowest = (1 if self.zero else 0) - self.bias
        exponent = max(exponent, lowest)
        steps = _round_even(value / Fraction(2) ** (exponent - self.mantissa_bits))
        # Codes of one exponent are consecutive, and a carry moves to the next one by itself.
        code = steps + ((exponent - lowest) << self.mantissa_bits)
        return max(code - (0 if self.zero else 1 << self.mantissa_bits), 0)

    def record(self):
        return {"kind": "floating", "bits": self.bits, "exponent_bits": self.exponent_bits,
                "mantissa_bits": self.mantissa_bits, "bias": self.bias, "signed": self.signed,
                "specials": self.specials, "zero": self.zero}


@dataclass(frozen=True)
class IntegerType:
    """A two's-complement or unsigned integer."""
    bits: int
    signed: bool = True

    def __post_init__(self):
        if type(self.bits) is not int or not 1 <= self.bits <= 64 or type(self.signed) is not bool:
            raise ValueError("integer types need 1 to 64 bits and a sign convention")

    @property
    def mlir(self):
        return f"i{self.bits}"

    @property
    def min(self):
        return -(1 << (self.bits - 1)) if self.signed else 0

    @property
    def max(self):
        return (1 << (self.bits - self.signed)) - 1

    def decode(self, code):
        if type(code) is not int or not 0 <= code < 1 << self.bits:
            raise ValueError(f"expected a {self.bits}-bit code")
        return code - (1 << self.bits) if self.signed and code >> (self.bits - 1) else code

    def encode(self, value, *, saturate=True):
        number = _round_even(Fraction(value))
        if not saturate and not self.min <= number <= self.max:
            raise ValueError(f"{value} is outside {self.bits} bits")
        return min(max(number, self.min), self.max) & ((1 << self.bits) - 1)

    def record(self):
        return {"kind": "signed_integer" if self.signed else "unsigned_integer", "bits": self.bits}


def only_scales(kind):
    """Is this the type of a scale? It has no sign and no fraction, so every number is a power of two."""
    return isinstance(kind, FloatType) and not kind.signed and not kind.mantissa_bits


def _type(record):
    if record["kind"] == "floating":
        fields = ("exponent_bits", "mantissa_bits", "bias", "signed", "specials", "zero")
        return FloatType(**{key: record[key] for key in fields})
    return IntegerType(record["bits"], record["kind"] == "signed_integer")


def _block(block):
    pairs = tuple(dict(block).items())
    for axis, size in pairs:
        if type(axis) not in (str, int) or not (size is None or type(size) is int and size > 0):
            raise ValueError("a block gives each axis a positive size, or None for the whole axis")
    if not pairs:
        raise ValueError("a block needs at least one axis")
    return pairs


def _blocked_shape(block, axes, shape):
    """The number of blocks along each axis. An axis the block does not name keeps one entry per element."""
    axes = list(axes)
    sizes = {axis if axis in axes else axes[axis]: size for axis, size in block} if all(
        axis in axes or type(axis) is int and -len(axes) <= axis < len(axes) for axis, _ in block) else None
    if sizes is None or len(axes) != len(shape):
        raise ValueError(f"a block over {[axis for axis, _ in block]} does not fit a tensor over {axes}")
    return tuple(-(-extent // (extent if sizes.get(axis, 1) is None else sizes.get(axis, 1)))
                 for axis, extent in zip(axes, shape))


@dataclass(frozen=True)
class BlockScale:
    """One factor for each block of elements, with an optional integer zero point."""
    type: FloatType | IntegerType
    block: tuple
    zero_point: IntegerType | None = None

    def __post_init__(self):
        object.__setattr__(self, "block", _block(self.block))

    def shape(self, axes, shape):
        return _blocked_shape(self.block, axes, shape)

    def record(self):
        row = {"type": self.type.record(), "block": [list(pair) for pair in self.block]}
        return row | ({"zero_point": self.zero_point.record()} if self.zero_point else {})


@dataclass(frozen=True)
class Codebook:
    """A table of element values for each block. The tensor stores indices into it."""
    index_bits: int
    block: tuple

    def __post_init__(self):
        _positive(self.index_bits, "codebook index bits")
        object.__setattr__(self, "block", _block(self.block))

    @property
    def entries(self):
        return 1 << self.index_bits

    def shape(self, axes, shape):
        return (*_blocked_shape(self.block, axes, shape), self.entries)

    def record(self):
        return {"index_bits": self.index_bits, "block": [list(pair) for pair in self.block]}


@dataclass(frozen=True)
class DataFormat:
    """A named tensor format: element type, block scales and codebook."""
    name: str
    element: FloatType | IntegerType
    scales: tuple[BlockScale, ...] = ()
    codebook: Codebook | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not isinstance(self.element, (FloatType, IntegerType)):
            raise ValueError("a data format needs a name and an element type")
        object.__setattr__(self, "scales", tuple(self.scales))

    @property
    def bits(self):
        """Stored bits per element, without its scales or codebook."""
        return self.codebook.index_bits if self.codebook else self.element.bits

    def planes(self, axes, shape):
        """The arrays that hold a tensor of this format: (type, shape) for elements, scales and codebooks."""
        element = IntegerType(self.codebook.index_bits, signed=False) if self.codebook else self.element
        planes = {"elements": (element, tuple(shape))}
        for level, scale in enumerate(self.scales):
            planes[f"scale{level}"] = (scale.type, scale.shape(axes, shape))
            if scale.zero_point:
                planes[f"zero_point{level}"] = (scale.zero_point, scale.shape(axes, shape))
        if self.codebook:
            planes["codebook"] = (self.element, self.codebook.shape(axes, shape))
        return planes

    def value(self, code, *factors, table=None):
        """The number one stored element stands for. A factor is a scale code, or (scale code, zero-point code)."""
        if len(factors) != len(self.scales) or bool(table) != bool(self.codebook):
            raise ValueError(f"{self.name}: supply one factor per scale level and the codebook, if there is one")
        value = self.element.decode(table[code] if table else code)
        for scale, factor in zip(self.scales, factors):
            factor, zero = factor if scale.zero_point else (factor, None)
            value = (value - (scale.zero_point.decode(zero) if scale.zero_point else 0)) * scale.type.decode(factor)
        return value

    def record(self, dtype=None):
        """The entry of a numerics view, stored under the name of the format.

        ``bits`` and ``name`` describe the element. ``dtype`` replaces the MLIR name where a design uses its own.
        """
        row = self.element.record()
        if row["kind"] == "floating" or dtype:
            row["name"] = dtype or self.element.mlir
        if self.scales:
            row["scales"] = [scale.record() for scale in self.scales]
        if self.codebook:
            row["codebook"] = self.codebook.record()
        return row

    @classmethod
    def from_record(cls, name, row):
        """Rebuild a format. A floating record without exponent widths only names a storage type, so it has none."""
        scales = tuple(BlockScale(_type(s["type"]), tuple(map(tuple, s["block"])),
                                  _type(s["zero_point"]) if "zero_point" in s else None) for s in row.get("scales", ()))
        codebook = row.get("codebook")
        return cls(name, _type(row), scales,
                   Codebook(codebook["index_bits"], tuple(map(tuple, codebook["block"]))) if codebook else None)


# An operation that moves or stores data without looking at it has this tag instead of a format.
BYTES = "bytes"

# Encodings with a common name. Any other exponent and mantissa split is written the same way.
E2M1 = FloatType(2, 1, specials="finite")
E2M3 = FloatType(2, 3, specials="finite")
E3M2 = FloatType(3, 2, specials="finite")
E4M3 = FloatType(4, 3, specials="nan_only")
E5M2 = FloatType(5, 2)
E8M0 = FloatType(8, 0, signed=False, specials="nan_only", zero=False)
F16, BF16, F32 = FloatType(5, 10), FloatType(8, 7), FloatType(8, 23)
INT4, INT8, INT32 = IntegerType(4), IntegerType(8), IntegerType(32)


def microscaling(name, element, *, axis, block=32, scale=E8M0, codebook=None):
    """An OCP Microscaling (MX) format: one power-of-two scale for each block along one axis."""
    return DataFormat(name, element, (BlockScale(scale, {axis: block}),), codebook)
