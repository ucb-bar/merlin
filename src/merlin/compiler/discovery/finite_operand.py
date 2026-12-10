"""Recover the bounded E4M3FN conversion from its typed pointwise source operations."""

import math
import struct

from xdsl.dialects import tensor
from xdsl.dialects.builtin import FloatAttr, NoneAttr, TensorType, f32
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import BlockArgument
from xdsl.ir.affine import AffineMap

from merlin.common.text import identifier
from merlin.contracts.numerics.recipes import e4m3_operand_bounds

from .certificate import PROVED_E4M3_EXPONENTS
from .readout_chain import _units


class _Mismatch(Exception):
    pass


def _require(test):
    if not test:
        raise _Mismatch


def _literal(scalar):
    _require(scalar.name == "arith.constant" and len(scalar.results) == 1 and not scalar.operands
             and not scalar.regions and not scalar.successors and _metadata(scalar, {"value"})
             and isinstance(scalar.value, FloatAttr) and scalar.value.type == f32)
    number = scalar.value.value.data
    _require(math.isfinite(number))
    return _bits(number)


def _bits(value):
    return ("f32", int.from_bytes(struct.pack(">f", value), "big"))


def _metadata(op, properties):
    return (set(op.properties) <= properties
            and not getattr(op.properties.get("fastmath"), "data", ())
            and all(key.startswith("prov.") for key in op.attributes))


def _clamp(source, limit):
    neg, pos = _bits(-limit), _bits(limit)
    lo = ("arith.select", ("olt", source, neg), neg, source)
    return ("arith.select", ("ogt", lo, pos), pos, lo)


def finite_operand_witness(value, recipe, positions):
    """Return the exact projection, conditional on the originating f32 argument being finite.

    Operand, threshold and clamp identities follow the SSA graph; provenance labels
    are irrelevant. An arbitrary FP8 input or an unrecognized producer returns None.
    """
    ty = value.type
    exponents = recipe.get("exponent_range")
    if (not isinstance(ty, TensorType) or str(ty.element_type) != "f8E4M3FN"
            or not isinstance(exponents, list) or len(exponents) != 2 or any(type(e) is not int for e in exponents)
            or not recipe.get("preserve_signed_zero")
            or any(recipe.get(key) != bound for key, bound in e4m3_operand_bounds(*exponents).items())):
        return None
    dims = ty.get_shape()
    source_block = value.owner.parent_block() if isinstance(value.owner, GenericOp) else None
    seen = {}
    origins = set()
    indices = set()

    def expression(val, depth):
        if val in seen:
            return seen[val]
        _require(depth <= 8 and isinstance(val.type, TensorType) and val.type.get_shape() == dims
                 and isinstance(val.type.encoding, NoneAttr))
        if isinstance(val, BlockArgument):
            _require(val.block is source_block and val.type.element_type == f32)
            origins.add(val.index)
            return ("arg", val.index)
        op = val.owner
        _require(op in positions and op.parent_block() is source_block)
        indices.add(positions[op])
        if isinstance(op, tensor.SplatOp):
            _require(len(op.operands) == len(op.results) == 1 and _metadata(op, set()))
            term = _literal(op.operands[0].owner)
        else:
            _require(isinstance(op, GenericOp) and len(op.results) == len(op.outputs) == 1
                     and op.results[0].type == op.outputs[0].type and len(op.body.blocks) == 1
                     and _metadata(op, {"indexing_maps", "iterator_types", "operandSegmentSizes"})
                     and [it.data.value for it in op.iterator_types] == ["parallel"] * len(dims)
                     and all(m.data == AffineMap.identity(len(dims)) for m in op.indexing_maps)
                     and len(op.indexing_maps) == len(op.inputs) + 1)
            block = op.body.block
            _require([arg.type for arg in block.args] == [item.type.element_type for item in (*op.inputs, *op.outputs)])
            args = {arg: expression(t, depth + 1) for arg, t in zip(block.args[:-1], op.inputs, strict=True)}
            instructions = list(block.ops)
            _require(1 < len(instructions) <= 7 + 1)
            for inst in instructions[:-1]:
                _require(not inst.regions and not inst.successors and len(inst.results) == 1)
                if inst.name == "arith.constant":
                    args[inst.results[0]] = _literal(inst)
                    continue
                _require(all(v in args for v in inst.operands))
                tag = inst.name
                if tag == "arith.cmpf":
                    _require(_metadata(inst, {"predicate", "fastmath"}) and inst.predicate.value.data in (2, 4))
                    tag = {2: "ogt", 4: "olt"}[inst.predicate.value.data]
                else:
                    _require(tag in ("arith.select", "arith.mulf", "math.absf", "arith.truncf")
                             and _metadata(inst, {"fastmath"}))
                args[inst.results[0]] = (tag, *(args[v] for v in inst.operands))
            last = instructions[-1]
            _require(last.name == "linalg.yield" and _metadata(last, set())
                     and len(last.operands) == 1 and last.operands[0] in args)
            term = args[last.operands[0]]
        seen[val] = term
        return term

    try:
        actual = expression(value, 0)
        _require(len(origins) == 1)
        arg, = origins
        clamped = _clamp(("arg", arg), recipe["max_magnitude"])
        flush = ("arith.select", ("olt", ("math.absf", clamped), _bits(recipe["flush_below"])),
                 ("arith.mulf", clamped, _bits(+0.0)), clamped)
        # The outer clamp is emitted by the framework conversion. It must preserve
        # everything the inner clamp admits. Decode its actual upper endpoint.
        outer = actual[1]
        _require(len(actual) == 2 and actual[0] == "arith.truncf" and len(outer) == 4
                 and outer[0] == "arith.select" and outer[2][0] == "f32")
        limit = struct.unpack(">f", int(outer[2][1]).to_bytes(4, "big"))[0]
        _require(limit >= recipe["max_magnitude"] and actual == ("arith.truncf", _clamp(flush, limit)))
        return {"source_argument": arg, "carrier_op": positions[value.owner], "source_ops": sorted(indices),
                "assumption": "finite binary32 elements", "carrier": "f8E4M3FN",
                "max_units": _units(recipe["max_magnitude"]), "flush_below_units": _units(recipe["flush_below"]),
                "outer_clamp_units": _units(limit), "flush_comparison": "strict_less_than",
                "zero_sign": "source sign from multiplication by positive zero", "exponent_range": list(exponents)}
    except (_Mismatch, IndexError, KeyError):
        return None


def finite_operand_terms(witness, name):
    if not identifier(name):
        raise ValueError("invalid theorem name")
    if witness["exponent_range"] != list(PROVED_E4M3_EXPONENTS):
        raise ValueError(f"FiniteOperand.lean is proved for E4M3 exponents {list(PROVED_E4M3_EXPONENTS)}, "
                         f"not {witness['exponent_range']}")
    bound, threshold, outer = [int(witness[k]) for k in ("max_units", "flush_below_units", "outer_clamp_units")]
    return (f"def {name} := Merlin.FiniteOperand.admissible {bound} {threshold} {outer} "
            f"(by decide) (by decide) (by decide)\n#print axioms {name}")
