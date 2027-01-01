"""An independent four-lane transfer with paired rows and bit-packed lookup entries."""

import pytest

from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.equations import Axis, BeatAxis, Bytes, PairedRows
from merlin.contracts.isa.packing import PackedTable, PairAxis, TileWrite


def value(term, **env):
    return Expr(str(term), set(env))(env)


def test_a_reset_starts_one_bound_even_across_different_writers():
    from types import SimpleNamespace

    from merlin.contracts.isa.effect_memory import EffectError, WriteCursors, footprints

    setup = SimpleNamespace(fields=[{"name": "restart", "bits": [3, 1]}], registers={})
    writer = SimpleNamespace(fields=[{"name": "send", "bits": [0, 1]}], registers={})
    layouts = {"ARM": setup, "PUSH": writer, "DRAIN": writer}
    design = SimpleNamespace(software={"configuration": {}}, configuration={}, numerics={"formats": {}})
    region = {"address": 48, "row_bytes": 8, "when": "send", "cursor_reset": "ARM.restart"}
    doc = {name: {"regions": [region]} for name in ("PUSH", "DRAIN")}
    writes = footprints(doc, layouts, set(layouts), design)
    cursors = WriteCursors(writes)

    def send(command, active=1):
        return writes[command].evaluate({"send": active}, 255, cursors=cursors)

    assert "unbounded" in send("DRAIN")
    cursors.observe("ARM", {"restart": 1}, {"restart"})
    assert "unbounded" in send("PUSH")
    cursors.observe("ARM", {"restart": 1}, set())
    assert send("PUSH", 0)["ranges"] == []
    assert send("DRAIN")["ranges"] == [[48, 56]]
    assert "unbounded" in send("PUSH")
    cursors.observe("ARM", {"restart": 1}, set())
    assert "unbounded" in send("DRAIN", None) and "unbounded" in send("DRAIN")
    cursors = WriteCursors(writes, at_origin=True)
    assert send("DRAIN")["ranges"] == [[48, 56]]
    assert "unbounded" in send("PUSH")
    cursors.observe("ARM", {"restart": 1}, set())
    assert send("PUSH")["ranges"] == [[48, 56]]
    region["cursor_reset"] = "ARM.unknown"
    with pytest.raises(EffectError, match="cursor reset"):
        footprints(doc, layouts, set(layouts), design)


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


def test_dual_store_selects_only_full_second_beats_and_rounds_metadata():
    from dataclasses import replace

    from merlin.contracts.formulas import all_of, negate
    from merlin.contracts.isa.equations import Equations
    from merlin.contracts.isa.packing import DualReadout, InterleavedRows, Sideband
    from merlin.contracts.isa.projections import RowDMA

    q = Symbols()
    store = RowDMA("store", q.dst, q.local, q.height, q.width, q.step)
    layout = DualReadout(select=q.fancy, rows=q.y, columns=q.x, raw="pixels",
                         converted="channels", max_bytes=7, lanes=Formula.constant(5))
    pair = InterleavedRows(Bytes(5), Bytes(16))
    tags = Sideband("tags", q.tags, Bytes(q.nbytes), 3)
    transfer = layout.writes(
        store, selector=q.flag, pitch=Bytes(q.step), mode=Equations(),
        port=pair, split=q.split, second=q.second, requires=negate(q.blocked),
        auxiliary=(tags.write(all_of(q.fancy, q.send)),),
    )
    raw, first, second, tags_out = transfer["regions"]
    assert str(transfer["values"]["x"]) == "width"
    assert str(transfer["values"]["y"]) == "height"
    assert str(transfer["values"]["fancy"]) == "flag"
    assert not value(raw["when"], fancy=1)
    assert value(first["when"], fancy=1)
    assert value(second["address"], dst=40) == 48
    assert value(second["when"], fancy=1, x=5, second=1)
    assert not value(second["when"], fancy=1, x=4, second=1)
    assert not value(first["requires"], x=6)
    assert value(tags_out["row_bytes"], nbytes=7) == 9
    assert not value(tags_out["when"], fancy=0, send=1)
    limited = replace(tags, address_bits=8).write(q.send)
    assert value(limited["requires"], tags=246, nbytes=7)
    assert not value(limited["requires"], tags=249, nbytes=7)
    assert not value(limited["requires"], tags=244, nbytes=7)
    with pytest.raises(ValueError, match="distinct"):
        replace(layout, columns=q.fancy)
    with pytest.raises(ValueError, match="even"):
        replace(pair, pitch=Bytes(3))
    with pytest.raises(ValueError, match="positive"):
        replace(tags, beat_bytes=0)
