"""Named contractions as the linalg.generic they abbreviate.

xDSL knows only `linalg.matmul`, with a body which cannot widen its operands.  Upstream defines every named
contraction as  out + cast(a) * cast(b)  in the result type (signed casts unless `cast_unsigned`), so the reader
replaces each one, in either syntax and at the same position, by that generic; no later stage sees a named form.
"""
from __future__ import annotations

from xdsl.builder import Builder
from xdsl.dialects import arith
from xdsl.dialects.builtin import AffineMapAttr, IntegerType, TensorType
from xdsl.dialects.linalg import Linalg
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Dialect, Operation
from xdsl.ir.affine import AffineDimExpr, AffineMap
from xdsl.irdl import IRDLOperation, irdl_op_definition, region_def, var_operand_def, var_result_def
from xdsl.parser import Parser

# name -> loop dims read by (a, b, out)
MAPS = {
    "matmul": ((0, 2), (2, 1), (0, 1)),
    "matmul_transpose_a": ((2, 0), (2, 1), (0, 1)),
    "matmul_transpose_b": ((0, 2), (1, 2), (0, 1)),
    "batch_matmul": ((0, 1, 3), (0, 3, 2), (0, 1, 2)),
    "batch_matmul_transpose_a": ((0, 3, 1), (0, 3, 2), (0, 1, 2)),
    "batch_matmul_transpose_b": ((0, 1, 3), (0, 2, 3), (0, 1, 2)),
    "batch_reduce_matmul": ((0, 1, 3), (0, 3, 2), (1, 2)),
    "matvec": ((0, 1), (1,), (0,)),
    "vecmat": ((1,), (1, 0), (0,)),
    "batch_matvec": ((0, 1, 2), (0, 2), (0, 1)),
    "batch_vecmat": ((0, 2), (0, 2, 1), (0, 1)),
    "dot": ((0,), (0,), ()),
    "contract": None,                      # states its own indexing_maps
}
EXTRA: dict = {}    # name -> function(name, operands, result types, attributes) -> GenericOp (see convolution.py)
_DROP = ("op_name__", "indexing_maps", "cast", "operandSegmentSizes", "operand_segment_sizes",
         "linalg.memoized_indexing_maps", "iterator_types")


def _generic(name: str, operands, result_types, attrs: dict) -> GenericOp:
    if name in EXTRA:
        return EXTRA[name](name, operands, result_types, attrs)
    if len(operands) != 3 or len(result_types) != 1 or not all(isinstance(x.type, TensorType) for x in operands):
        raise ValueError(f"linalg.{name} takes two tensor inputs, one tensor initial value and one result")
    maps = attrs.get("indexing_maps")
    if maps is not None:
        maps = [m.data for m in maps.data]
    elif MAPS[name] is None:
        raise ValueError(f"linalg.{name} needs indexing_maps")
    else:
        n = 1 + max(d for m in MAPS[name] for d in m)
        maps = [AffineMap(n, 0, tuple(AffineDimExpr(i) for i in m)) for m in MAPS[name]]
    if len(maps) != 3 or any(len(m.results) != len(x.type.get_shape()) for m, x in zip(maps, operands)):
        raise ValueError(f"linalg.{name}: indexing_maps do not match the operand ranks")
    if result_types[0] != operands[2].type:
        raise ValueError(f"linalg.{name}: the result type differs from the initial value")
    types = [x.type.element_type for x in operands]
    out, unsigned = types[2], "unsigned" in str(attrs.get("cast", ""))
    kept = {getattr(r, "position", None) for r in maps[2].results}
    iters = [IteratorTypeAttr.parallel() if d in kept else IteratorTypeAttr.reduction() for d in range(maps[0].num_dims)]

    @Builder.implicit_region(types)
    def body(args):
        def cast(x):
            if x.type == out:
                return x
            if not (isinstance(x.type, IntegerType) and isinstance(out, IntegerType) and x.type.width.data < out.width.data):
                raise ValueError(f"linalg.{name}: no implicit cast from {x.type} to {out}")
            return (arith.ExtUIOp if unsigned else arith.ExtSIOp)(x, out).results[0]
        a, b = cast(args[0]), cast(args[1])
        mul, add = (arith.MuliOp, arith.AddiOp) if isinstance(out, IntegerType) else (arith.MulfOp, arith.AddfOp)
        YieldOp(add(args[2], mul(a, b).results[0]).results[0])
    g = GenericOp(operands[:2], operands[2:], body, [AffineMapAttr(m) for m in maps], iters, result_types)
    g.attributes.update({k: v for k, v in attrs.items() if k not in _DROP})
    return g


def _parse(cls, parser: Parser) -> Operation:
    """linalg.NAME [indexing_maps = [...]] [{attrs}] ins(..) outs(..) [attrs = {..}] [{attrs}] [-> type]"""
    pos, attrs = parser.pos, {}
    if parser.parse_optional_keyword("indexing_maps"):
        parser.parse_punctuation("=")
        attrs["indexing_maps"] = parser.parse_attribute()
    attrs |= parser.parse_optional_attr_dict()
    operands = []
    for word in ("ins", "outs"):
        parser.parse_characters(word)
        parser.parse_punctuation("(")
        names = parser.parse_comma_separated_list(Parser.Delimiter.NONE, parser.parse_unresolved_operand)
        parser.parse_punctuation(":")
        types = parser.parse_comma_separated_list(Parser.Delimiter.NONE, parser.parse_type)
        parser.parse_punctuation(")")
        operands += parser.resolve_operands(names, types, pos)
    if parser.parse_optional_keyword("attrs"):
        parser.parse_punctuation("=")
    attrs |= parser.parse_optional_attr_dict()
    results = [parser.parse_type()] if parser.parse_optional_punctuation("->") else []
    try:
        return _generic(cls.name.split(".", 1)[1], operands, results, attrs)
    except ValueError as e:
        parser.raise_error(str(e), pos)


def _reader(name: str):
    """A registered carrier for the generic syntax; the custom syntax yields the linalg.generic directly."""
    return irdl_op_definition(type(f"Named_{name}", (IRDLOperation,), {
        "name": f"linalg.{name}", "arguments": var_operand_def(), "res": var_result_def(),
        "body": region_def(), "parse": classmethod(_parse)}))


def dialect() -> Dialect:
    names = [*MAPS, *EXTRA]
    own = {f"linalg.{n}" for n in names}
    return Dialect("linalg", [o for o in Linalg.operations if o.name not in own] + [_reader(n) for n in names],
                   list(Linalg.attributes))


def generalize(func) -> None:
    """Replace the named contractions read through the generic syntax."""
    for op in list(func.walk()):
        name = op.name.removeprefix("linalg.")
        if op.name.startswith("linalg.") and (name in MAPS or name in EXTRA):
            g = _generic(name, list(op.operands), [r.type for r in op.results], {**op.attributes, **op.properties})
            for new, old in zip(g.results, op.results):
                new.name_hint = old.name_hint
            op.parent_block().insert_op_before(g, op)
            for new, old in zip(g.results, op.results):
                old.replace_all_uses_with(new)
            op.detach()
            op.erase()
