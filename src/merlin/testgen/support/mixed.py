"""Bounded mixed-precision witnesses. Logical arithmetic never reads the packed bytes."""

from __future__ import annotations

import re
from hashlib import sha256
from math import prod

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
from merlin.contracts.numerics.declarations import BinaryFloat
from merlin.contracts.numerics.identity import product_contract
from merlin.contracts.numerics.scaled import Truncate
from merlin.contracts.views import Record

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
    data = bytearray(rows * k // 2)
    for i, j in np.ndindex(rows, k):
        role, y, x, pitch = ("activation", i, j, k) if left else ("weight", j, i, rows // 2)
        byte, shift = layout.offset(role, y, x, pitch=pitch, density=2)
        data[byte] |= int(codes[i, j]) << shift
    return values, scales, bytes(data + encoded.T.tobytes() + tables)


def _round(values: Values, fraction: int = 7, *, truncate: bool = False) -> Values:
    """All nonzero sampled intermediates have normal exponents in the admitted formats."""
    mantissa, power = np.frexp(values)
    rounded = (np.trunc if truncate else np.rint)(np.ldexp(mantissa, fraction + 1))
    return np.asarray(np.ldexp(rounded, power - fraction - 1), dtype=np.float64)


def _words(values: Values) -> Words:
    return np.asarray(_round(values).astype("<f4").view("<u4") >> 16, dtype=np.dtype("<u2"))


def _reference(sig: VirtualTileSignature, policy: Record, a: Values, b: Values,
               sa: Values, sb: Values, seed: Values) -> tuple[Values, Values, str]:
    """Vector arithmetic on logical operands with a deliberately changed rounding boundary."""
    m, n, k = sig.mnk
    products = a[:, None, :] * b[None, :, :]
    if not sig.lane_precision:
        sequential = seed.copy()
        for step in range(k):
            sequential = _round(sequential + products[:, :, step])
        # On this grid every product is a multiple of 1/64. With K <= 64,
        # shared-exponent alignment preserves those bits and the sum cannot wrap.
        once = seed + products.sum(axis=-1)
        if policy["reduction_cadence"] == "per_instruction":
            return once, sequential, "round_each_step"
        return sequential, once, "round_once"

    lanes = sig.lane_precision
    product = Truncate(3)
    if not policy["product"].startswith(product.key):
        raise ValueError("unsupported product rounding")
    width = len(lanes)
    total = np.zeros((m, n))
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


def _probe(design: Design, name: str, sig: VirtualTileSignature, contract: Record, seed: int) -> Record:
    m, n, k = sig.mnk
    if sig.result != "bf16" or k > 64 or m * n * k > 1 << 18:
        raise ValueError("requires a bounded BF16 tile with K up to 64")
    operand = contract["formats"]["operand"]
    layout = re.fullmatch(r"(?:fp\d+\.)?e(\d+)m(\d+)(?:\.raw)?", operand["name"])
    if not layout:
        raise ValueError("missing binary exponent and fraction widths")
    e, f = map(int, layout.groups())
    fmt = BinaryFloat(operand["name"], e, f, (1 << (e - 1)) - 1)
    if fmt.bits != operand["bits"] or e < 2 or f > 3:
        raise ValueError("inconsistent operand width")
    policy = contract["policy"]
    bias = design.numerics["policy"]["operand_scale"]["bias"] if sig.lane_precision else 0
    rng = np.random.default_rng(seed)
    a, sa, left = _operand(fmt, sig, policy, bias, rng, left=True)
    b, sb, right = _operand(fmt, sig, policy, bias, rng, left=False)
    if [len(left), len(right)] != [prod(shape) for shape in sig.shapes[:2]]:
        raise ValueError("packed payload does not fit the admitted tile ABI")
    initial = rng.choice(np.array([-.5, .25, 1.]), (m, n)) if sig.seeded else np.zeros((m, n))
    args = (left, right, _words(initial).tobytes()) if sig.seeded else (left, right)
    logical, alternative, rule = _reference(sig, policy, a, b, sa, sb, initial)
    expected = _words(logical)
    actual = np.frombuffer(evaluate_virtual_tile(design, name, *args), dtype="<u2").reshape(m, n)
    positive = _comparison(expected, actual)
    negative = _comparison(expected, _words(alternative))
    status = "mismatch" if positive["mismatches"] else ("sampled" if negative["mismatches"] else "inconclusive")
    return {
        "status": status, "logical_shapes": [[m, k], [k, n], [m, n]], "tensor_abi": contract["tensor_abi"],
        "packed_sha256": [sha256(arg).hexdigest() for arg in args],
        "expected_sha256": sha256(expected.tobytes()).hexdigest(), "words": expected.size,
        "seeded": sig.seeded, "operand_format": fmt.layout, "packed_format": sig.packed_format,
        "comparison": positive, "negative_control": {"rule": rule, **negative},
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
        "domain": "One signed normal tile with operand magnitudes in [1,4), optional scales 2^-2 to 2^2.",
        "execution": "CPU logical dyadics versus virtual tile bytes", "device_executed": False,
        "requires": ["quantizer_validation", "compiler_admission", "device_execution"], "rows": rows,
    }
