"""Execute contract-bound tiles in the independent interface reference."""

from functools import partial

import numpy as np

from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures
from merlin.verification.reference import ReferenceError, storage_dtype


def evaluator(designs, *, tables=None):
    """Bind evaluators only for mappings with executable numerical semantics."""
    designs = {design.name: design for design in designs}
    signatures = {name: virtual_tile_signatures(design) for name, design in designs.items()}
    return partial(_evaluate, designs, signatures, tables)


def _evaluate(designs, signatures, tables, op, env):
    name = op.op_name.data if op.name == "builtin.unregistered" else op.name
    if name == "merlin_iface.dispatch" and getattr(op.attributes.get("schedule"), "data", None) == "chain":
        body = op.regions[0].block
        local = {id(arg): env[id(value)] for arg, value in zip(body.args, op.operands, strict=True)}
        *members, end = body.ops
        for tile in members:
            results = _evaluate(designs, signatures, tables, tile, local)
            local.update((id(v), result) for v, result in zip(tile.results, results, strict=True))
        return [local[id(value)] for value in end.operands]
    row = name in ("m2m_contract.reduction", "merlin_iface.reduction")
    if not row and name not in ("m2m_contract.tile", "merlin_iface.tile"):
        return None
    unit, mapping = (op.attributes[name].data for name in ("unit", "mapping"))
    design = designs.get(unit)
    if design is None:
        raise ReferenceError(f"no selected design for tile unit {unit}")
    if op.attributes["design_sha256"].data != design.sha256:
        raise ReferenceError(f"{unit}.{mapping} has a different selected design")
    if row:
        from merlin.contracts.numerics.staged import digest, evaluate

        spec = design.software["mappings"].get(mapping, {})
        if (spec.get("operation") != "row_reduction" or len(op.operands) != 1 or len(op.results) != 1
                or getattr(op.attributes.get("contract_sha256"), "data", None) != digest(design, mapping)
                or getattr(op.attributes.get("axis"), "data", None) != str(spec["axis"])):
            raise ReferenceError("invalid reduction mapping")
        policy = design.reduction_policy(mapping)
        value = op.operands[0]
        data = np.asarray(env[id(value)])
        dtype = "f32" if policy["entry"] == "f32_rne" else "bf16"
        if (not data.ndim or min(data.shape) < 1 or data.shape[-1] > spec["max_width"]
                or data.shape != value.type.get_shape() or data.dtype != storage_dtype(dtype)
                or str(value.type.element_type) != dtype or str(op.results[0].type.element_type) != "bf16"
                or op.results[0].type.get_shape() != data.shape):
            raise ReferenceError("invalid reduction operand or result")
        try:
            return [evaluate(policy, data, tables).view(storage_dtype("bf16"))]
        except ValueError as error:
            raise ReferenceError(str(error)) from error
    if mapping in design.software.get("tile_operations", {}):
        from merlin.contracts.numerics.tile_functions import evaluate, signature

        inputs, results, fixed = signature(design, mapping)
        if [str(v.type) for v in op.operands] != inputs or [str(v.type) for v in op.results] != results:
            raise ReferenceError("bound operation does not match its declared signature")
        arrays = [np.asarray(env[id(v)]) for v in op.operands]
        for array, v in zip(arrays, op.operands, strict=True):
            if array.dtype != storage_dtype(str(v.type.element_type)) or array.shape != v.type.get_shape():
                raise ReferenceError("tile operand differs from the reference ABI")
        exponent = op.attributes["exponent"].value.data if fixed else None
        return evaluate(design, mapping, arrays, exponent)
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
    output = evaluate_virtual_tile(design, mapping, *(operand(value) for value in op.operands))
    result_type = op.results[0].type
    dtype = np.dtype(storage_dtype(str(result_type.element_type))).newbyteorder("<")
    return [np.frombuffer(output, dtype=dtype).reshape(result_type.get_shape())]


def exact_words(actual, expected):
    """Compare stored scalar bits, including the sign of zero."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    return actual.shape == expected.shape and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
