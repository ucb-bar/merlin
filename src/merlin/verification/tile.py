"""Execute contract-bound tiles in the independent interface reference."""

from functools import partial

import numpy as np

from merlin.contracts.dialects.virtual import evaluate_virtual_tile, is_anchored, virtual_tile_signatures
from merlin.verification.reference import ReferenceError, storage_dtype


def evaluator(designs):
    """Bind evaluators only for mappings with executable numerical semantics."""
    designs = {design.name: design for design in designs}
    signatures = {name: virtual_tile_signatures(design) for name, design in designs.items()}
    return partial(_evaluate, designs, signatures)


def answers_source_tiles_only(evaluate_bound):
    """Whether this is an :func:`evaluator`, which answers no placed call and nothing in the body of one."""
    return type(evaluate_bound) is partial and evaluate_bound.func is _evaluate


def anchored_words(activation, weight, seed=None, *, m, n, k):
    """Evaluate every cell of an anchored tile at once, equal bit for bit to ``anchored_tile``."""
    a = np.frombuffer(activation, np.uint8).astype(np.int64).reshape(m, 1, k)
    b = np.frombuffer(weight, np.uint8).astype(np.int64).reshape(1, n, k)
    seed = np.frombuffer(bytes(2 * m * n) if seed is None else seed, "<u2").astype(np.int64).reshape(m, n)
    for codes in (a, b):
        field = codes >> 3 & 15
        if np.any((codes != 0) & ((field == 0) | (field == 15) & (codes & 7 == 7))):
            raise ValueError("anchored dot expects finite normal FP8 or positive zero")
    field = seed >> 7 & 255
    if np.any((seed != 0) & ((field == 0) | (field == 255))):
        raise ValueError("anchored dot seed expects finite normal BF16 or positive zero")
    # The seed is one more term of the sum, and a zero term has no exponent.
    product = np.where((a != 0) & (b != 0), (8 | a & 7) * (8 | b & 7), 0)
    carry = product >> 7
    terms = np.dstack([product << 1 - carry, np.where(seed, 128 | seed & 127, 0)])
    exponent = np.dstack([(a >> 3 & 15) + (b >> 3 & 15) - 14 + carry, field - 127])
    anchor = np.where(terms, exponent, -1024).max(axis=2) + (k + 1).bit_length() + 1
    aligned = terms << 24 >> np.minimum(anchor[:, :, None] - np.where(terms, exponent, -1024), 63)
    total = np.where(np.dstack([(a ^ b) >> 7, seed >> 15]), -aligned, aligned).sum(axis=2)
    magnitude = np.abs(total)
    lead = np.frexp(magnitude.astype(np.float64))[1].astype(np.int64) - 1
    shift = np.maximum(0, lead - 7)
    rounded, remainder, twice = magnitude >> shift, magnitude & (1 << shift) - 1, 1 << shift
    rounded = (rounded << np.clip(7 - lead, 0, 7)) + (2 * remainder + (rounded & 1) > twice)
    exponent = lead + (rounded == 256) + anchor - 31 + 127
    # The headroom keeps the sum below 2**31, and these operand domains keep the exponent within 1 to 254,
    # so the wrap, the flush, and the clamp of the scalar form cannot occur.
    return np.where(total, (total < 0) << 15 | exponent << 7 | rounded & 127, 0).astype("<u2").tobytes()


def _evaluate(designs, signatures, op, env):
    name = op.op_name.data if op.name == "builtin.unregistered" else op.name
    if name not in ("m2m_contract.tile", "merlin_iface.tile"):
        return None
    unit, mapping = (op.attributes[name].data for name in ("unit", "mapping"))
    design = designs.get(unit)
    if design is None:
        raise ReferenceError(f"no selected design for tile unit {unit}")
    if op.attributes["design_sha256"].data != design.sha256:
        raise ReferenceError(f"{unit}.{mapping} has a different selected design")
    signature = signatures[unit].get(mapping)
    if signature is None or len(op.operands) not in ((2, 3) if signature.seeded else (2,)) or len(op.results) != 1:
        raise ReferenceError(f"{unit}.{mapping} has no executable reference for this tile form")

    def operand(value):
        array = np.asarray(env[id(value)])
        dtype = np.dtype(storage_dtype(str(value.type.element_type))).newbyteorder("<")
        if array.dtype != dtype or array.shape != value.type.get_shape():
            raise ReferenceError(f"{unit}.{mapping} operand differs from its declared tensor type")
        return array.tobytes()

    types = [value.type for value in (*op.operands, *op.results)]
    shapes = [*signature.shapes, *([signature.shapes[-1]] if len(op.operands) == 3 else [])]
    if ([type_.get_shape() for type_ in types] != shapes
            or [str(type_.element_type) for type_ in types] != [signature.element] * 2 + [signature.result] * (len(types) - 2)):
        raise ReferenceError(f"{unit}.{mapping} differs from the numerical reference ABI")
    m, n, k = signature.mnk
    evaluate = (partial(anchored_words, m=m, n=n, k=k) if is_anchored(design, mapping)
                else partial(evaluate_virtual_tile, design, mapping))
    output = evaluate(*(operand(value) for value in op.operands))
    result_type = op.results[0].type
    dtype = np.dtype(storage_dtype(str(result_type.element_type))).newbyteorder("<")
    return [np.frombuffer(output, dtype=dtype).reshape(result_type.get_shape())]


def exact_words(actual, expected):
    """Compare stored scalar bits, including the sign of zero."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    return actual.shape == expected.shape and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
