"""Independently named row operands, instruction modes and control fields."""
import pytest

from merlin.contracts.isa.controller import immediate_rows
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.operands import (
    Tile,
    assume,
    forward_rows,
    own,
    satisfy,
    trace,
)


def test_row_effects_follow_instruction_cases_and_reject_extra_guards():
    def case(value, *, scan=False, reverse=False, extra=False, output=own.result):
        def operate(swizzle, code, left, extent, constant):
            assume(not swizzle)
            assume(code == value)
            source = Tile("tiles", left, rows=extent, format="half")
            target = Tile("tiles", output, rows=extent, format="half")
            if scan:
                src, dst = (target, source) if reverse else (source, target)
                assume(forward_rows(src, dst, capacity=128))
            if extra:
                assume(not own.unmodeled)
            target[:] = source + constant

        (path,), _ = trace(operate)
        return path

    def bind(cases):
        return immediate_rows(cases, memories={"tiles": "physical"}, row_width="32", selector="code",
                              disabled="swizzle", formats={"half"}, operations={"adds"})

    scan = bind([case(12), case(20)])
    assert scan.count == "extent" and scan.addresses == ("left", "result")
    assert scan.immediate == "constant" and scan.guards == {"code": [12, 20], "swizzle": [0]}
    assert scan.effect["reads"] == [dict(memory="physical", row="left", rows="extent", columns="32")]
    assert scan.effect["writes"][0]["row"] == "result"
    stream = case(12, scan=True)
    env = {"swizzle": 0, "code": 12, "left": 32, "extent": 64, "result": 0}
    guard = Expr(bind([stream]).effect["requires"], set(env))
    for dest, count, allowed in ((16, 64, True), (32, 64, True), (48, 64, False), (96, 32, True), (96, 64, False)):
        fields = env | {"result": dest, "extent": count}
        assert satisfy(stream.record(), {(): fields}) == guard(fields) == allowed
    with pytest.raises(ValueError, match="guard"):
        bind([case(12, scan=True, reverse=True)])
    with pytest.raises(ValueError, match="guard"):
        bind([case(20, extra=True)])
    with pytest.raises(ValueError, match="ambiguous"):
        bind([case(12), case(20, output=own.another)])
    with pytest.raises(ValueError, match="ambiguous"):
        bind([case(12), case(12)])


def test_tiled_transfer_keeps_independent_pitch_padding_and_offset_bounds():
    from merlin.contracts.isa.effects import tiled_rows

    def access(groups, tail):
        return list(tiled_rows(
            "input", 100, groups=groups, columns=5, tile=8, element_bytes=2,
            row_stride=92, group_stride=6, row_tail=tail, column_tail=3,
            burst_tiles=2, offset_limit=256, when=True,
        ))

    body, last = access(2, 3)
    assert body["repeat"] == [[1, 96]] and body["requires"]
    assert last["address"] == 196 and last["rows"] == 5
    assert all(part["row_bytes"] == 74 and part["row_stride"] == 92 for part in (body, last))
    padded, = access(3, None)
    assert padded["repeat"] == [[3, 96]] and not padded["requires"]
