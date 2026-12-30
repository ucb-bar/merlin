"""Bounded mixed-precision witnesses. Logical arithmetic never reads the packed bytes."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isqrt, prod
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from merlin.common.digest import canonical_sha256
from merlin.contracts import Design
from merlin.contracts.dialects.virtual import (
    VirtualTileSignature,
    evaluate_virtual_tile,
    virtual_tile_signatures,
)
from merlin.contracts.numerics.blocks import PackedLayout
from merlin.contracts.numerics.continuation import ReductionOrder, Segment, order
from merlin.contracts.numerics.declarations import BinaryFloat
from merlin.contracts.numerics.identity import product_contract
from merlin.contracts.numerics.mx_block import mx_fp8_panels, mx_packed_panels
from merlin.contracts.numerics.scaled import Truncate
from merlin.contracts.views import Record

_Precision = TypeVar("_Precision", bound=np.float32 | np.float64)
SourceArray = NDArray[np.float32 | np.float64]
Values = NDArray[np.float64]
Words = NDArray[np.uint16]


def _operand(fmt: BinaryFloat, sig: VirtualTileSignature, policy: Record, bias: int,
             rng: np.random.Generator, *, left: bool) -> tuple[Values, Values, bytes]:
    """Draw signed normals in [1,4) by magnitude. Each row here is one K-vector."""
    m, n, k = sig.mnk
    rows = m if left else n
    f = fmt.fraction_bits
    base = np.arange(fmt.bias << f, (fmt.bias + 2) << f, dtype=np.uint8)
    sign = 1 << (fmt.bits - 1)
    alphabet = np.concatenate((base, base | sign))
    tables = bytearray()
    if book := sig.codebook:
        codes = rng.integers(0, book.entries, (rows, k), dtype=np.uint8)
        raw = np.empty_like(codes)
        for first in range(0, rows, book.group_size):
            table = rng.choice(alphabet, book.entries, replace=False)
            group = slice(first, first + book.group_size)
            raw[group] = table[codes[group]]
            bits = sum(int(code) << (book.entry_bits * i) for i, code in enumerate(table))
            tables.extend(bits.to_bytes(book.table_bytes, "little"))
    else:
        raw = codes = rng.choice(alphabet, (rows, k))
    fraction = (raw & ((1 << f) - 1)) / (1 << f)
    values = np.ldexp(np.where(raw & sign, -1., 1.) * (1 + fraction), ((raw & (sign - 1)) >> f) - fmt.bias)
    scales = np.ones((rows, 1))
    if not sig.lane_precision:
        return values, scales, (codes if left or sig.transposed else codes.T).tobytes()

    blocks = k // (2 * len(sig.lane_precision))
    powers = rng.integers(-2, 3, size=(rows, blocks))
    scales = np.exp2(powers)
    encoded = (powers + bias).astype(np.uint8)
    if not sig.packed_format:
        words = np.concatenate((codes, encoded), axis=1)
        return values, scales, (words if left else words.T).tobytes()

    layout = PackedLayout(activation=policy["activation_pairs"], weight=policy["weight_pairs"])
    return values, scales, _pack_pairs(layout, codes, encoded, bytes(tables), left=left)


def _pack_pairs(layout: PackedLayout, codes: NDArray[np.uint8], encoded: NDArray[np.uint8],
                tables: bytes, *, left: bool) -> bytes:
    rows, k = codes.shape
    data = bytearray(rows * k // 2)
    for i, j in np.ndindex(rows, k):
        role, y, x, pitch = ("activation", i, j, k) if left else ("weight", j, i, rows // 2)
        byte, shift = layout.offset(role, y, x, pitch=pitch, density=2)
        data[byte] |= int(codes[i, j]) << shift
    return bytes(data + encoded.T.tobytes() + tables)


def _round(values: Values, fraction: int = 7, *, truncate: bool = False) -> Values:
    """All nonzero sampled intermediates have normal exponents in the admitted formats."""
    mantissa, power = np.frexp(values)
    rounded = (np.trunc if truncate else np.rint)(np.ldexp(mantissa, fraction + 1))
    return np.asarray(np.ldexp(rounded, power - fraction - 1), dtype=np.float64)


def _words(values: Values) -> Words:
    return np.asarray(_round(values).astype("<f4").view("<u4") >> 16, dtype=np.dtype("<u2"))


def _expand(words: Words) -> Values:
    if words.dtype != np.dtype("<u2") or np.any((words & 0x7f80) == 0x7f80):
        raise ValueError("expected finite BF16 words")
    return np.asarray((words.astype("<u4") << 16).view("<f4"), dtype=np.float64)


def add_returned(lhs: Words, rhs: Words) -> Words:
    """Negative control for a proposed host sum of separately rounded BF16 results."""
    if lhs.shape != rhs.shape:
        raise ValueError("cannot add results with different shapes")
    result = _words(_expand(lhs) + _expand(rhs))
    if np.any((result & 0x7f80) == 0x7f80):
        raise ValueError("host sum overflowed BF16")
    return result


def _reference(sig: VirtualTileSignature, policy: Record, a: Values, b: Values,
               sa: Values, sb: Values, seed: Values) -> tuple[Values, Values, str]:
    """Vector arithmetic on logical operands with a deliberately changed rounding boundary."""
    k = sig.mnk[2]
    products = a[:, None, :] * b[None, :, :]
    if not sig.lane_precision:
        sequential = seed.copy()
        for step in range(k):
            sequential = _round(sequential + products[:, :, step])
        if policy["reduction_cadence"] == "per_instruction":
            # Align real terms in units of the sum's least significant bit.
            # The admitted headroom accommodates every term without wrapping.
            acc = policy["accumulation"]
            terms = np.concatenate((seed[:, :, None], products), axis=2)
            largest = np.frexp(np.abs(terms).max(axis=-1))[1] - 1
            unit = largest + acc["headroom_bits"] - acc["aligned_fraction_bits"]
            aligned = np.trunc(np.ldexp(terms, -unit[:, :, None]))
            return np.ldexp(aligned.sum(axis=-1), unit), sequential, "round_each_step"
        return sequential, seed + products.sum(axis=-1), "round_once"

    lanes = sig.lane_precision
    product = Truncate(3)
    if not policy["product"].startswith(product.key):
        raise ValueError("unsupported product rounding")
    width = len(lanes)
    total = seed.copy()
    plain = total.copy()
    for start in range(0, k, width):
        partial = np.zeros_like(total)
        for lane, (_, bits) in enumerate(lanes):
            # Admitted block models truncate to three fraction bits. Neither
            # saturation nor flushing can occur for product magnitudes in [1,16).
            term = _round(products[:, :, start + lane], product.fraction_bits, truncate=True)
            partial = _round(_round(partial, bits) + term, bits)
        group = start // (2 * width)
        scale = sa[:, group, None] * sb[None, :, group]
        total = _round(total + _round(scale * partial))
        plain += scale * products[:, :, start:start + width].sum(axis=-1)
    return total, plain, "scaled_dot_round_once"


def _comparison(reference: Words, actual: Words) -> Record:
    indices = np.argwhere(reference != actual)
    first = None
    if len(indices):
        i, j = map(int, indices[0])
        first = {"cell": [i, j], "expected": int(reference[i, j]), "observed": int(actual[i, j])}
    return {"mismatches": len(indices), "first": first}


@dataclass(frozen=True)
class SourceProduct:
    inputs: tuple[SourceArray, ...]
    accumulator: SourceArray
    rounded: NDArray[np.float32]
    comparison: Record

    def windows(self) -> tuple[SourceProduct, Record]:
        """Make each row one disjoint spatial patch, preserving channel-major K order."""
        lhs, rhs = self.inputs[-2:]
        m, k = lhs.shape
        n = rhs.shape[1]
        height = next(h for h in range(isqrt(m), 0, -1) if m % h == 0)
        width = m // height
        # Prefer 2 x 2 patches. Smaller or odd K still permits a horizontal patch.
        kh, kw = (2, 2) if k % 4 == 0 else (1, 2 if k % 2 == 0 else k)
        channels = k // (kh * kw)
        patches = lhs.reshape(height, width, channels, kh, kw)
        image = patches.transpose(2, 0, 3, 1, 4).reshape(1, channels, height * kh, width * kw)
        filters = np.ascontiguousarray(rhs.T.reshape(n, channels, kh, kw))

        def nchw(value: NDArray[_Precision]) -> NDArray[_Precision]:
            return np.ascontiguousarray(value.T.reshape(1, n, height, width))

        args: tuple[SourceArray, ...] = (np.ascontiguousarray(image), filters, *map(nchw, self.inputs[:-2]))
        source = SourceProduct(args, nchw(self.accumulator), nchw(self.rounded), self.comparison)
        return source, {"kernel": [kh, kw], "stride": [kh, kw], "output_grid": [height, width],
                        "per_group_mkn": [m, k, n], "residual": len(self.inputs) == 3}


@dataclass(frozen=True)
class ProductSample:
    """One draw in logical and packed coordinates, with two different rounding rules."""

    lhs: Values
    rhs: Values
    initial: Values | None
    packed: tuple[bytes, ...]
    expected: Words
    alternative: Words
    rule: str
    grid_bits: int = 5
    wide_source: bool = False

    def source(self) -> SourceProduct:
        """Return exact source inputs and a single integer oracle.

        Magnitudes below 4 with up to three fraction bits and scales down to
        1/4 lie on a 1/32 grid. Cancellation probes use a finer grid and
        FP64. Bound every partial sum so host reduction order cannot matter.
        """
        args = (self.lhs, self.rhs) if self.initial is None else (self.initial, self.lhs, self.rhs)
        scale = 1 << self.grid_bits
        dtype = np.float64 if self.wide_source else np.float32
        lhs, rhs = self.lhs * scale, self.rhs * scale
        seed = 0 if self.initial is None else self.initial * scale**2
        if any(np.any(x != np.trunc(x)) for x in (lhs, rhs, seed)):
            raise ValueError("source product leaves the exact dyadic grid")
        precision = np.finfo(dtype).nmant + 1
        if np.any(np.abs(lhs) @ np.abs(rhs) + np.abs(seed) > 2**precision):
            raise ValueError("source product exceeds the exact accumulation bound")
        numerator = lhs.astype(np.int64) @ rhs.astype(np.int64) + np.asarray(seed, dtype=np.int64)
        def as_source(value: Values) -> SourceArray:
            if self.wide_source:
                return np.ascontiguousarray(value, dtype=np.float64)
            return np.ascontiguousarray(value, dtype=np.float32)

        accumulator = as_source(numerator / scale**2)
        words = _words(accumulator.astype(np.float64))
        rounded = (words.astype("<u4") << 16).view("<f4")
        comparison = _comparison(self.expected, words)
        comparison.update(words=words.size,
                          verdict="counterexample" if comparison["mismatches"] else "sample_agreement")
        return SourceProduct(tuple(map(as_source, args)), accumulator, rounded, comparison)


def _cancellation(sig: VirtualTileSignature, fmt: BinaryFloat, policy: Record) -> ProductSample:
    """Cancel two equal products and place a tiny residual before or after the pair."""
    m, n, k = sig.mnk
    if not sig.seeded or sig.lane_precision or k < 3 or m < 3:
        raise ValueError("cancellation needs a seeded dense product, three rows and three reduction terms")
    high = sig.max_exponent or policy["encoding"]["admitted_codes"][1][1] >> fmt.fraction_bits
    if not 1 <= high < (1 << fmt.exponent_bits) or not 1 <= fmt.bias <= 8:
        raise ValueError("unsupported normal exponent interval for an exact wide source")
    low = 1 << fmt.fraction_bits
    sign = 1 << (fmt.bits - 1)

    def terms(rows: int, *, negate: bool) -> tuple[Values, bytes]:
        powers = high - np.arange(rows) % high
        codes = np.zeros((rows, k), dtype=np.uint8)
        codes[:, 0] = powers << fmt.fraction_bits
        codes[:, 1] = codes[:, 0] | (sign if negate else 0)
        codes[:, 2] = low
        if not negate:
            codes[1::2, 2] = 0
            codes[-1, 1:] = 0  # Retain a noncancelling row for the omission check.
        exponent = ((codes & (sign - 1)) >> fmt.fraction_bits).astype(int) - fmt.bias
        values = np.ldexp(np.where(codes & sign, -1., 1.), exponent)
        return np.where(codes, values, 0.), (codes if not negate or sig.transposed else codes.T).tobytes()

    a, left = terms(m, negate=False)
    b, right = terms(n, negate=True)
    initial = np.zeros((m, n))
    initial[1::2] = 2. ** (2 * (1 - fmt.bias))
    actual, _, _ = _reference(sig, policy, a, b, np.ones((m, 1)), np.ones((n, 1)), initial)
    packed = left, right, _words(initial).tobytes()
    return ProductSample(a, b.T, initial, packed, _words(actual), _words(initial + a @ b.T),
                         "round_once", grid_bits=fmt.bias - 1, wide_source=True)


def product_sample(design: Design, sig: VirtualTileSignature, contract: Record, seed: int,
                   *, form: str = "round_once") -> ProductSample:
    m, n, k = sig.mnk
    if sig.result != "bf16" or k > 64 or m * n * k > 1 << 18:
        raise ValueError("requires a bounded BF16 tile with K up to 64")
    operand = contract["formats"]["operand"]
    fmt = BinaryFloat.from_record(operand)
    if (fmt.exponent_bits < 2 or fmt.fraction_bits > 3 or fmt.bits > 8
            or not 1 <= fmt.bias < (1 << fmt.exponent_bits) - 1):
        raise ValueError("mixed probe requires two encodable normal exponents")
    policy = contract["policy"]
    if form == "cancellation":
        return _cancellation(sig, fmt, policy)
    if form != "round_once":
        raise ValueError("unknown product probe form")
    bias = design.numerics["policy"]["operand_scale"]["bias"] if sig.lane_precision else 0
    rng = np.random.default_rng(seed)
    a, sa, left = _operand(fmt, sig, policy, bias, rng, left=True)
    b, sb, right = _operand(fmt, sig, policy, bias, rng, left=False)
    if [len(left), len(right)] != [prod(shape) for shape in sig.shapes[:2]]:
        raise ValueError("packed payload does not fit the admitted tile ABI")
    initial = rng.choice(np.array([-.5, .25, 1.]), (m, n)) if sig.seeded else np.zeros((m, n))
    args = (left, right, _words(initial).tobytes()) if sig.seeded else (left, right)
    logical, alternative, rule = _reference(sig, policy, a, b, sa, sb, initial)

    def expanded(values: Values, scales: Values) -> Values:
        return values * scales.repeat(k // scales.shape[1], axis=1)

    return ProductSample(expanded(a, sa), expanded(b, sb).T, initial if sig.seeded else None,
                         args, _words(logical), _words(alternative), rule)


def _continuation(design: Design, name: str, sig: VirtualTileSignature, contract: Record,
                  fold: ReductionOrder, first: ProductSample, seed: int) -> Record:
    """Draw a second panel. Decode its bytes separately from the logical recurrence."""
    m, n, k = sig.mnk
    fmt = BinaryFloat.from_record(contract["formats"]["operand"])
    bias = design.numerics["policy"]["operand_scale"]["bias"] if sig.lane_precision else 0
    rng = np.random.default_rng(seed)
    policy = contract["policy"]
    a, sa, left = _operand(fmt, sig, policy, bias, rng, left=True)
    b, sb, right = _operand(fmt, sig, policy, bias, rng, left=False)
    incoming = _expand(first.expected)
    logical, _, _ = _reference(sig, policy, a, b, sa, sb, incoming)
    expected = _words(logical)
    if sig.seeded:
        second = evaluate_virtual_tile(design, name, left, right, first.expected.tobytes())
        restarted = evaluate_virtual_tile(design, name, left, right, bytes(m * n * 2))
    else:
        lhs, rhs = first.packed
        panels = [(lhs, rhs), (left, right)]
        if sig.packed_format:
            second = mx_packed_panels(panels, m, n, sig.lane_precision, sig.packed_format, k)
        else:
            second = mx_fp8_panels(panels, m, n, sig.lane_precision)
        restarted = evaluate_virtual_tile(design, name, left, right)
    actual = np.frombuffer(second, dtype="<u2").reshape(m, n)
    fresh = np.frombuffer(restarted, dtype="<u2").reshape(m, n)
    parts = (Segment(0, k, "initial"), Segment(k, 2 * k, "seed" if sig.seeded else "resident"))
    return {
        "order": fold.record(), "plan": fold.check(2 * k, parts),
        "second_operands": [sha256(arg).hexdigest() for arg in (left, right)],
        "expected_sha256": sha256(expected.tobytes()).hexdigest(),
        "comparison": _comparison(expected, actual),
        "negative_control": {"rule": "add_restarted_result", **_comparison(expected, add_returned(first.expected, fresh))},
    }


def _probe(design: Design, name: str, sig: VirtualTileSignature, contract: Record, seed: int) -> Record:
    sample = product_sample(design, sig, contract, seed)
    m, n, k = sig.mnk
    fmt = BinaryFloat.from_record(contract["formats"]["operand"])
    args, expected = sample.packed, sample.expected
    actual = np.frombuffer(evaluate_virtual_tile(design, name, *args), dtype="<u2").reshape(m, n)
    positive = _comparison(expected, actual)
    negative = _comparison(expected, sample.alternative)
    status = "mismatch" if positive["mismatches"] else ("sampled" if negative["mismatches"] else "inconclusive")
    extra: Record = {}
    if fold := order(sig, contract["policy"], design.numerics.get("policy", {})):
        carried = _continuation(design, name, sig, contract, fold, sample, seed + 1)
        extra["continuation"] = carried
        if carried["comparison"]["mismatches"]:
            status = "mismatch"
    return {
        **extra,
        "status": status, "logical_shapes": [[m, k], [k, n], [m, n]], "tensor_abi": contract["tensor_abi"],
        "packed_sha256": [sha256(arg).hexdigest() for arg in args],
        "expected_sha256": sha256(expected.tobytes()).hexdigest(), "words": expected.size,
        "seeded": sig.seeded, "operand_format": fmt.layout, "operand_bias": fmt.bias,
        "packed_format": sig.packed_format,
        "comparison": positive, "negative_control": {"rule": sample.rule, **negative},
    }


def qualify_mixed(design: Design, *, seed: int = 97) -> Record:
    """Check a reproducible tile per floating mapping. No inference from a format or name alone."""
    if type(seed) is not int or seed < 0:
        raise ValueError("expected a nonnegative integer seed")
    tiles = virtual_tile_signatures(design)
    rows = []
    for name in sorted(design.software["mappings"]):
        sig = tiles.get(name)
        contract = product_contract(design, name, sig)
        if contract["formats"]["operand"]["kind"] != "floating":
            continue
        row: Record = {"mapping": name, "semantics_sha256": canonical_sha256(contract)}
        if sig is None:
            row.update(status="refused", reason="no executable tile for this numerical policy and ABI")
        else:
            try:
                row.update(_probe(design, name, sig, contract, seed))
            except ValueError as error:
                row.update(status="refused", reason=str(error))
        rows.append(row)
    return {
        "schema": "merlin.testgen.mixed_equivalence.v1", "design_sha256": design.sha256, "seed": seed,
        "domain": "Signed normal panels with operand magnitudes in [1,4), optional scales 2^-2 to 2^2.",
        "execution": "CPU logical dyadics versus virtual tile bytes", "device_executed": False,
        "requires": ["quantizer_validation", "compiler_admission", "device_execution"], "rows": rows,
    }
