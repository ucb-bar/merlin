"""Local schedule proposals. Call the enclosing schedule checker before admitting any change."""
from dataclasses import dataclass, replace

from .ir import Const, Loop, Ptr, Scaled, Select, Sum, Var, add, mul, select
from .primitives import PrimitiveError, _map_calls, _subst_call


def _check(loop):
    if loop.iter_args or loop.yields or loop.results:
        raise PrimitiveError("a carried token needs a separate event schedule")
    for op in loop.body:
        if isinstance(op, Loop):
            _check(op)
        elif op.stages or op.awaits or op.produces:
            raise PrimitiveError("cannot duplicate an explicit event")


def prefetch(loop: Loop, *, prefix: int, distance: int = 1) -> tuple:
    """Propose moving the first prefix statements ahead by distance iterations.

    The enclosing schedule checker must prove the destination survives until use.
    """
    _check(loop)
    if type(prefix) is not int or not 0 < prefix < len(loop.body):
        raise PrimitiveError("prefetch requires a producer prefix and consumers")
    if type(distance) is not int or not 1 <= distance < loop.extent or distance > 4096:
        raise PrimitiveError("prefetch distance must fit the loop and the expansion budget")

    def at(body, index):
        return _map_calls(body, lambda call: _subst_call(call, loop.var, index))

    loads, uses = loop.body[:prefix], loop.body[prefix:]
    count = loop.extent - distance
    prologue = tuple(op for i in range(distance) for op in at(loads, Const(i)))
    steady = at(loads, add(Var(loop.var), distance)) + uses
    drain = tuple(op for i in range(count, loop.extent) for op in at(uses, Const(i)))
    return (*prologue, replace(loop, extent=count, body=steady), *drain)


def _index(value, k, pair, offset, factor):
    """Specialize K = factor * pair + offset, including peeled iterations and edge predicates."""
    def sub(v):
        return _index(v, k, pair, offset, factor)

    if isinstance(value, Ptr):
        return Ptr(value.tensor, sub(value.offset))
    if value == Var(k):
        return add(mul(factor, pair), offset)
    if isinstance(value, Sum):
        return add(*(sub(v) for v in value.terms))
    if isinstance(value, Scaled):
        return mul(value.factor, sub(value.expr))
    if isinstance(value, Select):
        if value.var != k:
            return select(value.var, value.equals, sub(value.then), sub(value.other))
        group, residue = divmod(value.equals - offset, factor)
        if residue or group < 0:
            return sub(value.other)
        if isinstance(pair, Const):
            return sub(value.then if pair.value == group else value.other)
        return select(pair, group, sub(value.then), sub(value.other))
    return value


def unroll(loop: Loop, *, factor: int, remainder: str = "peel") -> tuple:
    """Keep a counted main loop. Specialize edge predicates and emit any tail in order."""
    _check(loop)
    if remainder != "peel" or type(factor) is not int or not 1 <= factor <= 4096:
        raise PrimitiveError("expected a positive unroll factor and a peeled remainder")

    def turn(group, offset):
        def specialize(call):
            def values(items):
                return tuple((k, _index(v, loop.var, group, offset, factor)) for k, v in items)

            return replace(call, args=values(call.args), sets=values(call.sets), assumes=values(call.assumes))
        return _map_calls(loop.body, specialize)

    groups, tail = divmod(loop.extent, factor)
    main = ()
    if groups:
        body = tuple(op for lane in range(factor) for op in turn(Var(loop.var), lane))
        main = (replace(loop, extent=groups, body=body),)
    return main + tuple(op for lane in range(tail) for op in turn(Const(groups), lane))


@dataclass(frozen=True)
class StripedRows:
    """A fixed-pitch slot mapping for a contiguous group of equal-sized banks."""

    slots: int
    pitch: int
    bank_rows: int
    banks: int

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in (self.slots, self.pitch, self.bank_rows, self.banks)):
            raise PrimitiveError("invalid row striping geometry")
        if -(-self.slots // self.banks) * self.pitch > self.bank_rows:
            raise PrimitiveError("striped slots exceed bank capacity")

    def place(self, row, group, lane: int):
        """Map slot banks * group + lane. The schedule checks dynamic bounds and row widths."""
        if type(lane) is not int or lane < 0:
            raise PrimitiveError("expected a nonnegative lane")
        offset, bank = divmod(lane, self.banks)
        return add(row, mul(self.pitch, add(group, offset)), bank * self.bank_rows)
