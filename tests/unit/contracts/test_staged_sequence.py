"""A four-lane controller with an optional index stream and a local result path."""

from dataclasses import replace

import pytest

from merlin.contracts.controllers import (
    Bytes,
    Equations,
    InterleavedRows,
    LoopInputs,
    PackedTable,
    PairAxis,
    PairedTiles,
    PanelFormat,
    PanelLoads,
    PitchedPlane,
    RowBuffer,
    Rows,
    Schedule,
    Sequencer,
    Stage,
    TileGrid,
    footprint,
    invalidates,
)
from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    bits,
    whole,
    word,
)
from merlin.contracts.iteration import MATMUL

v = Symbols()
lanes = Formula.constant(4)
fields = SourceRegisters(
    (bits("base", 9, 0), bits("step", 15, 10)), (bits("length", 2, 0),)
)


def value(expr, **env):
    return Expr(str(expr), set(env))(env)


def test_plane_truncates_before_zero_pitch_and_row_rules():
    plane = PitchedPlane(fields["base"], fields["step"], fields["length"])
    request = plane.read(
        "index", v.start, Bytes(5), stride=v.pitch, rows=plane.rows(v.n), when=v.take
    )
    for n in range(18):
        assert value(request.transfer.rows.value, n=n) == max(1, n % 8)
    for pitch in range(130):
        assert value(request.transfer.stride.value, pitch=pitch) == (pitch % 64 or 5)
    assert value(request.transfer.address.value, start=1027) == 3
    with pytest.raises(ValueError, match="one source field"):
        _ = fields["missing"]
    with pytest.raises(ValueError, match="one source field"):
        _ = SourceRegisters(fields.rs1, fields.rs1)["step"]
    with pytest.raises(ValueError, match="fixed"):
        replace(plane, address=whole("addr")[0])
    with pytest.raises(ValueError, match="distinct"):
        replace(plane, count=fields["step"])


def test_auxiliary_commands_are_counted_by_enabled_request_not_by_beats():
    grid = TileGrid(MATMUL.bind(v.x, v.y, v.z), (v.p, v.q, v.r), lanes, 1024)
    data = PanelFormat(Formula.constant(1), Formula.constant(2))
    loads = PanelLoads(grid, {"FETCH": data.load("lhs", v.src, v.pitch)})
    table = PackedTable(entries=8, beat_bytes=4, count_bits=3, null_disables=True)
    a = table.request("left", v.left, v.books, 4)
    b = table.request("right", v.right, v.books, 4)
    stage = loads.fetch(limit=v.limit, INDEX=(a, b))
    assert set(stage.counts) == {"FETCH", "INDEX"}
    assert set(stage.equations) == {"loads_src", "src_blocks"}
    assert value(stage.reads["requires"], src=32, limit=32, skip_src=0) == 0
    assert value(stage.reads["requires"], src=32, limit=32, skip_src=1) == 1
    left, right = stage.reads["regions"][-2:]
    for x in (0, 8):
        for y in (0, 12):
            issued = value(left["when"], left=x) + value(right["when"], right=y)
            assert value(stage.counts["INDEX"], left=x, right=y) == issued
    assert value(stage.counts["INDEX"], left=None, right=12) is None
    assert value(left["requires"], books=8) == 0
    assert value(left["row_bytes"], books=7) == 28
    with pytest.raises(ValueError, match="conditional"):
        loads.fetch(limit=v.limit, INDEX=())
    with pytest.raises(ValueError, match="repeated"):
        loads.fetch(limit=v.limit, FETCH=(a,))
    with pytest.raises(ValueError, match="null-address"):
        replace(table, null_disables=False).request("left", v.left, v.books, 4)


def test_split_stores_keep_local_traffic_out_of_the_host_footprint():
    tiles = PairedTiles(
        rows=PairAxis(v.x, v.pair, lanes),
        columns=PairAxis(v.y, v.dual, lanes),
        columns_per_unit=2,
        column_tail=v.tail,
        address_limit=v.max_addr,
        offset_limit=v.max_off,
    )
    rows = InterleavedRows(Bytes(4), Bytes(16))
    stage = tiles.store(
        "SAVE",
        v.dest,
        rows.port(v.split, v.extra, when=v.save),
        pitches=(v.row, v.col),
        local=("KEEP", v.keep, v.more),
        valid=v.ready,
    )
    assert value(stage.counts["SAVE"], save=0, iter_x=2, iter_y=3) == 0
    assert (
        value(stage.counts["KEEP"], keep=1, iter_x=2, iter_y=3, st_pad_x=4, more=1) == 9
    )
    assert value(stage.writes["regions"][0]["when"], save=0) == 0
    with pytest.raises(ValueError, match="enable"):
        tiles.store(
            "SAVE",
            v.dest,
            rows.port(v.split, v.extra),
            pitches=(v.row, v.col),
            valid=v.ready,
        )


def test_stages_reject_ambiguous_or_missing_effects():
    class Layout:
        rocc = word(0x0B)
        SIZE = Command(0, fields)
        GO = Command(1, SourceRegisters())

    isa = InstructionCatalog(encoding=Layout())
    family = isa.sequencer(launch=Layout.GO, slots=1)
    family.setting(Layout.SIZE, "Set length", port="size")
    family(Layout.GO, "Launch")

    class Scan(Sequencer):
        command = "GO"
        source = "Test"
        constants = Equations()
        when = v.n > 0
        overwrites = invalidates()
        steps = (
            Stage(equations=Equations(m=v.n * 2), reads=footprint()),
            Stage(counts=Equations(RUN=v.m), writes=footprint()),
        )

        def inputs(self):
            r = self.registers.size
            return LoopInputs.panels({"n": r.length}, src=(r.base, r.step))

        def stages(self):
            return self.steps

    with pytest.raises(ValueError, match="explicit regions"):
        Stage(reads={})
    with pytest.raises(ValueError, match="two port groups"):
        LoopInputs.panels({"n": v.n}, src=(v.base, v.pitch), src_stride=v.stride)
    class Stream(Schedule, command="GO", source="Other"):
        constants = Equations()
        when = v.n > 0
        overwrites = invalidates()

        def schedule(self, r):
            return LoopInputs.panels({"n": r.size.length}), Stage(reads=footprint(), writes=footprint())

    assert str(Stream(isa).expand().inputs.values["n"]) == "SIZE.length"
    with pytest.raises(ValueError, match="hardware"):
        class Incomplete(Stream, command="NEW"):
            pass

    scan = Scan(isa)
    launch = scan.expand()
    assert str(launch.inputs.strides["src_stride"]) == "SIZE.step"
    assert str(launch.equations[0]["m"]) == "n * 2"
    for extra in (Stage(counts=Equations(RUN=v.n)), Stage(equations=Equations(m=v.n))):
        scan.steps = (*Scan.steps, extra)
        with pytest.raises(ValueError, match="repeated"):
            scan.expand()
    for steps in (Scan.steps[:1], (*Scan.steps, Stage(reads=footprint()))):
        scan.steps = steps
        with pytest.raises(ValueError, match="exactly one"):
            scan.expand()


def test_row_storage_is_one_checked_relation():
    rows = RowBuffer("lines", "sram", Rows(v.n), Bytes(v.w * 2))
    assert rows.bind({"sram": "RAM.mem"})["lines"] == {
        "rtl": "RAM.mem",
        "rows": "n",
        "row_bytes": "w * 2",
    }
    with pytest.raises(ValueError, match="backing"):
        rows.bind({"other": "RAM.mem"})
    with pytest.raises(TypeError, match="byte"):
        replace(rows, width=Rows(8))
