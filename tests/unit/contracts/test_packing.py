"""An independent four-lane transfer with paired rows and bit-packed lookup entries."""

import pytest

from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.equations import Axis, BeatAxis, Bytes, PairedRows
from merlin.contracts.isa.packing import PackedTable, PairAxis, TileWrite


def value(term, **env):
    return Expr(str(term), set(env))(env)


@pytest.mark.parametrize("paired", [0, 1])
def test_pair_axis_preserves_lane_count(paired):
    q = Symbols()
    axis = PairAxis(q.tiles, q.group, Formula.constant(4))
    for tiles in range(1, 9):
        for tail in range(4):
            env = {"tiles": tiles, "group": paired, "trim": tail}
            count = value(axis.iterations, **env)
            assert count == (tiles + paired) // (paired + 1)
            assert count * value(axis.width, **env) - value(axis.padding(q.trim), **env) == 4 * tiles - tail
    assert value(axis.iterations, tiles=5, group=None) is None
    with pytest.raises(TypeError, match="symbolic"):
        PairAxis(q.tiles, True, q.width)


def test_tables_round_once_and_refuse_unrepresentable_beats():
    q = Symbols()
    for entries in (5, 8):
        stream = PackedTable(entries=entries, beat_bytes=4, count_bits=3, null_disables=True)
        read = stream.read("symbols", q.base, q.tables, 3)
        assert value(read["when"], base=0) == 0
        for n in range(1, 32):
            nbytes = ((3 * n * entries + 31) // 32) * 4
            assert value(read["row_bytes"], tables=n) == nbytes
            assert value(read["requires"], tables=n) == (nbytes < 32)
    with pytest.raises(ValueError, match="positive"):
        PackedTable(entries=3, beat_bytes=0, count_bits=2, null_disables=False)


def test_partial_column_never_sends_a_second_beat():
    q = Symbols()
    grid = TileWrite(Axis(q.height, Bytes(64)), BeatAxis(q.width, Bytes(16), complete=q.full))
    port = PairedRows(
        split=q.pair,
        width=Bytes(4),
        pitch=Bytes(8),
        offset=Bytes(4),
        second_when=q.enable,
    )
    body, tail, other, _ = grid.emit(
        port,
        "dest",
        q.start,
        rows=q.n,
        tail="partial",
        tail_rows=q.remaining,
        offset_limit=Formula.constant(128),
        requires=(),
    )
    assert value(body["requires"], height=2, width=4) == 1
    assert value(body["requires"], height=3, width=1) == 0
    assert value(tail["address"], start=256, height=2) == 320
    assert value(body["repeat"][0][0], width=3) == 3
    assert value(other["repeat"][0][0], full=2) == 2
    with pytest.raises(TypeError, match="two-beat"):
        TileWrite(grid.columns, grid.columns)
