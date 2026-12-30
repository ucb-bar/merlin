"""A six-row, eight-column writeback and a mixed-width seed port."""

from dataclasses import replace

import pytest

from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.equations import Bytes, PairedRows
from merlin.contracts.isa.packing import PairAxis
from merlin.contracts.isa.paired import PairedTiles, PanelFormat


def value(expr, **env):
    return Expr(str(expr), set(env))(env)


def test_two_axis_output():
    q = Symbols()
    out = PairedTiles(
        rows=PairAxis(q.y, q.long, Formula.constant(6)),
        columns=PairAxis(q.x, q.wide, Formula.constant(8)),
        columns_per_unit=4,
        column_tail=q.crop,
        address_limit=Formula.constant(4096),
        offset_limit=Formula.constant(1024),
    )
    env = {"y": 5, "x": 3, "long": 1, "wide": 1, "crop": 1, "trim": 2, "emit": 1, "halves": 1}
    for name, expr in out.geometry(q.trim).items():
        env[name] = value(expr, **env)
    assert env["rows_last"] == 4
    assert env["pair_pad"] == 2
    assert value(out.requests(q.emit), **env) == 6
    assert value(out.requests(q.emit, split=q.halves), **env) == 10
    port = PairedRows(split=q.long, width=Bytes(8), pitch=Bytes(16), offset=Bytes(8), second_when=q.long)
    body, tail, other, _ = out.write(port, q.dest, q.pitch, pitches=(q.dy, q.dx))
    env.update(dest=32, pitch=32, dy=256, dx=64)
    assert value(body["requires"], **env)
    assert value(tail["address"], **env) == 544
    assert value(other["repeat"][0][0], **env) == 1
    env["dest"] = 4096
    assert not value(body["requires"], **env)
    with pytest.raises(ValueError, match="distinct"):
        replace(out, columns=out.rows)
    with pytest.raises(ValueError, match="positive"):
        replace(out, columns_per_unit=0)


@pytest.mark.parametrize("choice, width, burst", [(0, 4, 2), (1, 2, 4)])
def test_panel_selection(choice, width, burst):
    q = Symbols()
    wide = PanelFormat(Formula.constant(4), Formula.constant(2))
    narrow = PanelFormat(Formula.constant(2), Formula.constant(4))
    op, panel, limit = narrow.select(q.code, wide).load("out", q.start, q.local)
    assert op == "out" and str(panel.stride) == "start_stride"
    assert value(panel.enabled, start=128, skip_start=1) == 0
    assert value(panel.element, code=choice) == width
    assert value(limit, code=choice) == burst
    with pytest.raises(ValueError, match="named panel"):
        narrow.load("out", q.ptr + 4, q.local)
