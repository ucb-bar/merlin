"""Does an operation compute exactly ``out = init + sum of ext(lhs) * ext(rhs)``, and with which maps?

Every route that replaces a contraction by something else -- a device command, an integer kernel, a
named op -- keeps the operand values, the index maps and the accumulator, and nothing else of the
body. Asking only whether the body holds a multiply and an add lets a zero point, a doubled product,
an unsigned operand or a product that wraps pass for a plain one, and the replacement then computes
something else without an error. This is the one reader of that question: it accounts for every
operation of the body, and it says by name what does not fit.

Nothing here knows a target or a framework. The index maps are read, never assumed from an operand's
shape, because two square matrices have the same shape whichever way round they are read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from merlin.common import mlir_query as mq

from . import shapes as KS

#: Widenings that keep every value of their input, and whether they read it as unsigned.
_WIDENINGS = {"arith.extsi": False, "arith.extui": True, "arith.extf": False}
_PRODUCTS = {"arith.muli": "arith.addi", "arith.mulf": "arith.addf"}

#: The index maps a named contraction has by definition, for a module whose text does not print them.
_NAMED_MAPS: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {
    "linalg.matmul": ((0, 2), (2, 1), (0, 1)),
    "linalg.matmul_transpose_a": ((2, 0), (2, 1), (0, 1)),
    "linalg.matmul_transpose_b": ((0, 2), (1, 2), (0, 1)),
    "linalg.batch_matmul": ((0, 1, 3), (0, 3, 2), (0, 1, 2)),
    "linalg.batch_matmul_transpose_a": ((0, 3, 1), (0, 3, 2), (0, 1, 2)),
    "linalg.batch_matmul_transpose_b": ((0, 1, 3), (0, 2, 3), (0, 1, 2)),
}


class NotAProduct(ValueError):
    """The operation is not ``init + sum of ext(lhs) * ext(rhs)``; says what it does instead."""


@dataclass(frozen=True)
class SumOfProducts:
    """``out[o] = init[o] + sum over the reduction dims of ext(lhs[l]) * ext(rhs[r])``."""

    #: Loop dim per operand axis, for lhs, rhs and out. An axis indexed by a compound expression
    #: (a convolution's ``position * stride + tap``) is ``None``.
    maps: tuple[tuple[int | None, ...], tuple[int | None, ...], tuple[int | None, ...]]
    #: Loop dims summed over.
    reduced: frozenset[int]
    loops: int
    #: Whether lhs and rhs are read as unsigned integers. Their storage types do not say.
    unsigned: tuple[bool, bool] = (False, False)

    def is_matrix_product(self, *, shared_rhs: bool = False) -> bool:
        """``out[b.., m, n] += lhs[b.., m, k] * rhs[b.., k, n]``: no transpose, broadcast or gap.

        ``shared_rhs`` also admits one ``rhs[k, n]`` for the whole batch.
        """
        lhs, rhs, out = self.maps
        if None in (*lhs, *rhs, *out) or len(out) < 2 or len(lhs) != len(out):
            return False
        (*batch, m, n), k = out, lhs[-1]
        return (
            lhs == (*batch, m, k)
            and (rhs == (*batch, k, n) or (shared_rhs and rhs == (k, n)))
            and self.reduced == {k}
            and len({*out, k}) == len(out) + 1 == self.loops
        )


def _width(value) -> int | None:
    width = getattr(getattr(value.type, "width", None), "data", None)
    return width if isinstance(width, int) else None


def _factor(value) -> tuple[Any, bool]:
    """``(source, read as unsigned)`` behind the widenings of one factor or of the product."""
    unsigned = None
    while (name := mq.op_name(value.owner) if hasattr(value.owner, "operands") else None) in _WIDENINGS:
        step = _WIDENINGS[name]
        if unsigned is not None and step != unsigned:
            raise NotAProduct("the body widens one value both as signed and as unsigned")
        unsigned = step
        value = value.owner.operands[0]
    return value, bool(unsigned)


def _read_body(block) -> tuple[bool, bool]:
    """``(lhs unsigned, rhs unsigned)`` of a body that is exactly the accumulation, or a refusal."""
    if len(block.args) != 3:
        raise NotAProduct(f"the body reads {len(block.args) - 1} inputs, not two")
    lhs, rhs, accumulator = block.args
    yielded = block.last_op
    if yielded is None or mq.op_name(yielded) != "linalg.yield" or len(yielded.operands) != 1:
        raise NotAProduct("the body does not yield one value")

    def named(value, expected) -> Any:
        owner = value.owner
        name = mq.op_name(owner) if hasattr(owner, "operands") else "a block argument"
        if name not in expected:
            raise NotAProduct(f"the body computes {name} where a plain product has {' or '.join(sorted(expected))}")
        return owner

    add = named(yielded.operands[0], set(_PRODUCTS.values()))
    if accumulator not in add.operands:
        raise NotAProduct("the body does not add to the accumulator")
    term = add.operands[1 - list(add.operands).index(accumulator)]
    product, widened_unsigned = _factor(term)
    multiply = named(product, {mul for mul, plus in _PRODUCTS.items() if plus == mq.op_name(add)})
    factors = [_factor(value) for value in multiply.operands]
    sources = [source for source, _ in factors]
    if sources != [lhs, rhs] and sources != [rhs, lhs]:
        other = next((s.owner for s in sources if s is not lhs and s is not rhs and hasattr(s.owner, "operands")), None)
        raise NotAProduct(
            f"the body multiplies the result of {mq.op_name(other)}, not the two inputs"
            if other is not None
            else "the body does not multiply its two inputs"
        )
    signs = dict(zip(map(id, sources), (unsigned for _, unsigned in factors)))
    unsigned = (signs[id(lhs)], signs[id(rhs)])
    if product is not term:
        # The product is formed in a narrower type than it is summed in. That loses nothing only
        # when the narrow type holds every product and is widened by the product's own sign.
        widths = [_width(value) for value in (lhs, rhs, product)]
        if None in widths or widths[0] + widths[1] > widths[2] or widened_unsigned != all(unsigned):
            raise NotAProduct("the body rounds or wraps each product before it adds it")
    accounted = 2 + 1 + sum(1 for op in block.ops if mq.op_name(op) in _WIDENINGS)
    if len(list(block.ops)) != accounted:
        extra = sorted({mq.op_name(op) for op in block.ops} - {*_WIDENINGS, *_PRODUCTS, *_PRODUCTS.values()})
        raise NotAProduct(f"the body holds more than one product and one sum: {', '.join(extra)}")
    return unsigned


def sum_of_products(op) -> SumOfProducts:
    """Read ``op`` as a sum of products, or raise :class:`NotAProduct` with what it does instead."""
    name = mq.op_name(op)
    inputs = len(getattr(op, "inputs", ())) or max(len(op.operands) - len(op.results), 0)
    if inputs != 2 or len(op.operands) != 3 or len(op.results) != 1:
        raise NotAProduct(f"{name} reads {inputs} inputs, not two")
    maps = KS.indexing_maps(op)
    if maps is None:
        if name not in _NAMED_MAPS:
            raise NotAProduct(f"{name} states no index maps")
        dims = _NAMED_MAPS[name]
    else:
        if len(maps) != 3:
            raise NotAProduct(f"{name} states {len(maps)} index maps, not three")
        dims = tuple(tuple(KS._dim_position(expr) for expr in results) for results in maps)
    kinds = KS._iterator_types(op)
    if kinds is None:
        if name not in _NAMED_MAPS:
            raise NotAProduct(f"{name} states no iterator types")
        kinds = ["reduction" if dim not in _NAMED_MAPS[name][2] else "parallel" for dim in range(len(dims[2]) + 1)]
    reduced = frozenset(dim for dim, kind in enumerate(kinds) if kind == "reduction")
    if not reduced:
        raise NotAProduct(f"{name} sums over nothing")
    if op.regions and op.regions[0].blocks:
        if len(op.regions) != 1 or len(op.regions[0].blocks) != 1:
            raise NotAProduct(f"{name} has more than one block")
        unsigned = _read_body(op.regions[0].blocks[0])
    else:
        cast = next((table["cast"] for table in mq._attr_tables(op) if table.get("cast") is not None), None)
        unsigned = (cast is not None and "unsigned" in str(cast),) * 2
    return SumOfProducts(maps=dims, reduced=reduced, loops=len(kinds), unsigned=unsigned)


def signed_refusal(op) -> str | None:
    """Why ``op`` is not a sum of products of values read in their own signed type, or ``None``."""
    if mq.op_name(op).startswith("linalg.conv") and len(op.operands) == 3 and KS.indexing_maps(op) is None:
        return None  # a named convolution over two inputs is a signed sum of products by definition
    try:
        product = sum_of_products(op)
    except NotAProduct as why:
        return str(why)
    if any(product.unsigned):
        side = "both operands" if all(product.unsigned) else f"operand {product.unsigned.index(True)}"
        return f"the body reads {side} as unsigned, which the signed element type does not say"
    return None


def matrix_product_refusal(op, *, shared_rhs: bool = False) -> str | None:
    """Why ``op`` is not a signed ``lhs[.., M, K] @ rhs[.., K, N]``, or ``None`` when it is exactly that.

    ``shared_rhs`` also admits one rank-two right operand for a whole batch.
    """
    why = signed_refusal(op)
    if why is None and not sum_of_products(op).is_matrix_product(shared_rhs=shared_rhs):
        why = "the index maps are not lhs[..., M, K] @ rhs[..., K, N]; they state a transpose or a broadcast"
    return why
