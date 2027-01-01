"""A three-slot sequencer and asymmetric tiles independent of the bundled designs."""

from dataclasses import replace

import pytest

from merlin.contracts.controllers import VisitAxis
from merlin.contracts.formulas import Formula, Symbols, negate
from merlin.contracts.isa.contraction import (
    ElementWidths,
    MatrixLayout,
    Panel,
    PanelLoads,
)
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.effects import footprint
from merlin.contracts.isa.equations import Equations, LoopInputs
from merlin.contracts.isa.fields import packed
from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    bits,
    word,
)
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.isa.sequence import Schedule, Stage
from merlin.contracts.isa.spatial import PoolWindow
from merlin.contracts.isa.stencil import (
    Bias,
    Conv2D,
    FilterPlane,
    ImagePlane,
    Stencil,
)
from merlin.contracts.isa.transitions import Controllers
from merlin.contracts.isa.traversal import ProductStages
from merlin.contracts.isa.visits import Visits

v = Symbols()
stages = ProductStages("CAPTURE", "DOT", "AGAIN")


def value(expr, **env):
    return Expr(str(expr), set(env))(env)


def test_setup_port_names_the_fields_of_its_command():
    class Stream:
        rocc = word(0x0B)
        LIMIT = Command(2, port="limit", rs1=(bits("rows", 7, 0),))
        START = Command(3, SourceRegisters(), description="Start streaming.")

    isa = InstructionCatalog(encoding=Stream())
    isa.sequencer(Stream, launch=Stream.START, slots=3)
    assert str(isa.registers("START").limit.rows) == "LIMIT.rows"
    with pytest.raises(TypeError, match="second"):
        isa.sequencer(Stream, launch=Stream.START, slots=3, second=Stream.LIMIT)


def test_flags_and_integer_masks_use_different_operators():
    class Stream:
        rocc = word(0x0B)
        limit = SourceRegisters(rs1=(bits("rows", 4, 0, step=2), bits("send", 5), bits("stop", 6)))
        KNOBS = Command(2, limit, port="control")
        RUN = Command(3, SourceRegisters(), description="Stream the rows.")

    isa = InstructionCatalog(encoding=Stream())
    loop = isa.sequencer(Stream, launch=Stream.RUN, slots=2)
    c = isa.registers("RUN").control
    assert str(v.active == c.send) == "active == KNOBS.send"
    loop.require(c.send & ~c.stop, Stream.limit.fits(rows=v.length))
    for send in (0, 1):
        for stop in (0, 1):
            for n in (1, 30, 32):
                env = {"KNOBS.send": send, "KNOBS.stop": stop, "length": n}
                assert value(loop.launch_guard, **env) == (not send or stop or n == 30)
    assert value(~(c.send ^ c.stop), **{"KNOBS.send": 1, "KNOBS.stop": 1})
    assert value(c.rows ^ 6, **{"KNOBS.rows": 12}) == 10
    assert value(c.rows & 6, **{"KNOBS.rows": 12}) == 4
    assert value(c.rows & c.send, **{"KNOBS.rows": 12, "KNOBS.send": 1}) == 0
    with pytest.raises(ValueError, match="condition"):
        loop.require(c.send | c.rows)
    with pytest.raises(TypeError, match="flag"):
        _ = ~c.rows
    with pytest.raises(TypeError, match="predicate"):
        loop.require(c.send, c.rows)


def test_launch_scope_and_decoder_names_are_checked():
    class Layout:
        rocc = word(0x0B)
        SET = Command(4, rs1=(bits("size", 4, 0),), port="primary")
        AUX = Command(5, rs1=(bits("size", 4, 0),), port="secondary")
        START = Command(6, SourceRegisters())
        COPY = Command(7, SourceRegisters(), rtl="BURST")

    isa = InstructionCatalog(encoding=Layout())
    group = isa.sequencer(launch=Layout.START, slots=3)
    group.latch(Layout.AUX, "Set secondary size")
    group.latch(Layout.SET, "Choose the size")
    group(Layout.START, "Launch")
    assert isa.aliases == {"BURST": "COPY"}

    class Scan(Schedule, command="START", source="Example"):
        when = v.length > 0
        constants = Equations()
        counts = Equations(stages.uniform(v.length, Formula.constant(2)), BURST=v.words)
        overwrites = (v.SET, 1),

        def schedule(self, r):
            inputs = LoopInputs(shape={"length": r.primary.size})
            return inputs, Stage(equations=Equations(words=v.length * 2), counts=self.counts,
                                 reads=footprint(), writes=footprint())

    scan = Scan(isa)
    assert str(scan.registers.secondary.size) == "AUX.size"
    with pytest.raises(ValueError, match="duplicate"):
        group.latch(Layout.SET, "Ambiguous")
    with pytest.raises(AttributeError, match="setup port"):
        _ = scan.registers.unknown
    launch = scan.expand()
    assert launch.expansion(isa.controllers["START"], stages)["slots"] == 3
    assert str(launch.inputs.shape["length"]) == "SET.size"
    assert value(launch.counts["BURST"], words=8) == 8
    with pytest.raises(ValueError, match="no such field"):
        _ = scan.registers.primary.sizes
    with pytest.raises(ValueError, match="distinct declared setup"):
        group.settings("COPY")
    with pytest.raises(ValueError, match="sequencer launch"):
        isa.registers("COPY")
    with pytest.raises(ValueError, match="repeated"):
        replace(launch, overwrites=((v.SET, 1), (v.SET, v.write))).invalidated()

    class Collision:
        rocc = word(0x0B)
        RIGHT = Command(1, SourceRegisters(), rtl="LEFT")
        LEFT = Command(2, SourceRegisters())

    with pytest.raises(ValueError, match="ambiguous RTL"):
        _ = InstructionCatalog(encoding=Collision()).aliases


def test_product_counts_and_addresses_keep_different_guards():
    grid = MatrixLayout(
        widths=ElementWidths(16, 32), tile=4, offset_bits=18, bounds={"a": v.A, "b": v.B, "c": v.C},
        padding=(v.end_a, v.end_b, v.end_c),
    )
    port = Panel("X", v.src, v.pitch, v.local_pitch, v.skip, 2, layout=grid)
    with pytest.raises(TypeError, match="symbolic address spacing"):
        replace(port, spacing=0)
    weights = replace(port, name="Y", base=v.rhs)
    output = grid.output("Z", (v.dst, v.pitch), v.skip, pitch=v.local_pitch, full=Formula.constant(0))
    with pytest.raises(ValueError, match="at most one seed"):
        _ = port @ weights + port + port
    loop = output.write(port @ weights)
    model = loop.stationary(
        "lhs",
        stages,
        source="Example",
        bypass=v.other,
        skip=v.off,
        local=v.local,
        requires=(negate(v.x), negate(v.y)),
        overwrites={},
    )
    axes = {"a": 3, "b": 5, "c": 2}
    assert [value(model.counts[key], **axes) for key in stages.order] == [30, 6, 24]
    env = dict(**axes, other=0, off=0, local=0, x=0, y=0, end_a=0, end_b=1, end_c=2)
    assert value(model.reads["requires"], **env)
    assert value(model.when, **(env | {"x": 1}))
    assert not value(model.reads["requires"], **(env | {"x": 1}))
    assert not value(model.writes["requires"], **(env | {"end_c": 4}))
    with pytest.raises(ValueError, match="three ordered"):
        replace(grid, bounds={"a": v.A, "c": v.C})

    assert loop.layout is grid
    loads = PanelLoads(grid.tiles, {"COPY": ("lhs", port, 2)})
    assert value(loads.enables["loads_X"], src=9, skip=0)
    assert not value(loads.enables["loads_X"], src=0, skip=0)
    assert not value(loads.bounds(v.limit)[0], src=64, limit=64, skip=0)
    assert value(loads.bursts.counts["COPY"], **axes, loads_X=1, X_blocks=2) == 3


def test_stencil_reuse_with_and_without_a_pool_stage():
    zero, one = Formula.constant(0), Formula.constant(1)
    image = ImagePlane(v.base, (v.height, v.width), v.depth, v.depth)
    out = replace(image, base=v.dst)
    convolution = Conv2D(image, FilterPlane(v.filter, v.side, v.depth), stride=one, dilation=one,
                         vertical=(zero, zero), horizontal=(zero, zero), expand=v.expand)
    result = convolution + Bias(v.bias, one, 2)
    window = PoolWindow(stride=one, size=one, left=zero, top=zero, field_bits=2)
    pooled = result.max_pool(window, bypass=v.plain, image=(v.small_h, v.small_w), counter_bits=6)
    with pytest.raises(TypeError, match="bias port"):
        out.write(convolution)
    with pytest.raises(ValueError, match="without pooling"):
        out.write(pooled).channels_last()
    output = Fields(SourceRegisters(packed("batches", "rows", "columns", "channels", width=8)), scope="TILE")
    filters = Fields(SourceRegisters(packed("y", "x", "z", width=8)), scope="KERNEL")
    tile = Stencil(
        tile=tuple(output), reduction=tuple(filters),
        product=out.write(pooled),
        batch=v.batch,
        before_pool=(v.raw_h, v.raw_w),
        counter_bits=10,
        offset_bits=16,
    )
    for wrong in ((filters.y, filters.x, output.rows), (filters.y, filters.x), (filters.y, filters.x, v.depth)):
        with pytest.raises(ValueError, match="distinct fields"):
            replace(tile, reduction=wrong)
    def visits(**inputs):
        return Visits(tuple(tuple(value(x, **inputs) for x in (axis.extent, *axis.pattern))
                            for axis in tile.visits(4)))

    env = {
        "plain": 1,
        "expand": 0,
        "rows": 2,
        "columns": 5,
        "batches": 3,
        "channels": 9,
        "z": 5,
        "y": 3,
        "x": 2,
        "raw_h": 4,
        "raw_w": 10,
    }
    groups = 3 * 2 * 3 * 2
    assert list(visits(**env)) == [3 * 2 * 2] * groups
    assert list(visits(**(env | {"plain": 0}))) == [3 * 4 * 3] * groups
    assert list(visits(**(env | {"expand": 1, "rows": 3}))) == ([6] * 4 + [3] * 4 + [6] * 4) * 3
    with pytest.raises(ValueError, match="width"):
        replace(tile, counter_bits=0)


def test_periodic_visits_handle_tails_and_skipped_groups():
    with pytest.raises(ValueError, match="visit count"):
        VisitAxis(v.rows, ())
    for pattern in [(2,), (0, 4), (1, 0, 3), (2, 1, 0, 7)]:
        axis = VisitAxis(v.rows, tuple(Formula.constant(x) for x in pattern))
        for n in range(1, 24):
            visits = Visits(((n, *pattern),))
            expected = list(filter(None, (pattern[i % len(pattern)] for i in range(n))))
            assert list(visits) == expected
            assert value(axis.total(), rows=n) == visits.products == sum(expected)
            assert value(axis.total(active_only=True), rows=n) == visits.groups == len(expected)
    assert Visits(((10**12, 1, 3), (5, 2, 0))).products == 12 * 10**12
    assert Visits.resolve((("rows", "pitch"),), {"rows": 1, "pitch": 2}, {"pitch"}) is None


def test_transfer_widths_come_from_the_element_formats():
    widths = ElementWidths(16, 64)
    assert value(widths.full_if(v.bit), bit=1) == 8
    assert value(widths.narrow_if(v.bit), bit=1) == 2
    assert value(widths.narrow_if(v.bit), bit=None) is None
    with pytest.raises(ValueError, match="whole-byte"):
        ElementWidths(6, 32)
    with pytest.raises(ValueError, match="smaller"):
        ElementWidths(64, 16)


def test_setup_roles_declared_at_the_instruction_follow_their_command():
    class Layout:
        rocc = word(0x0B)
        SIZE = Command(4, rs1=(bits("n", 4, 0),), port="size")
        OFFSET = Command(5, rs1=(bits("n", 4, 0),), rtl="SHIFT", port="offset")
        GO = Command(6, SourceRegisters())

    isa = InstructionCatalog(encoding=Layout())
    group = isa.sequencer(launch=Layout.GO, slots=1)
    offset = group.latch(Layout.OFFSET)
    size = group.latch(Layout.SIZE)
    bound = group.settings()
    assert list(bound.values()) == [isa["OFFSET"], isa["SIZE"]]
    group(Layout.GO, "Launch")
    ports = isa.registers("GO")
    assert str(ports.offset.n) == str(offset.n) == "SHIFT.n"
    assert str(ports.size.n) == str(size.n) == "SIZE.n"
    group.require(offset.n < size.n)

    class Scan(Schedule, command="GO", source="Test"):
        when = v.length > 0
        constants = Equations()
        counts = Equations(ISSUE=v.length)
        overwrites = ()

        def schedule(self, r):
            inputs = LoopInputs(shape={"length": r.size.n, "start": r.offset.n})
            return inputs, Stage(counts=self.counts, reads=footprint(), writes=footprint())

    launch = Scan(isa).expand()
    inputs = launch.inputs
    for condition in (launch.when, launch.reads["requires"], launch.writes["requires"]):
        guard = Expr(str(condition), {"SHIFT.n", "SIZE.n", "length"})
        assert guard({"SHIFT.n": 1, "SIZE.n": 2, "length": 2})
        assert not guard({"SHIFT.n": 2, "SIZE.n": 2, "length": 2})
    state = Controllers({"controllers": isa.controllers, "instructions": isa.build()})
    state.issue(0, "OFFSET", {"n": 2})
    state.issue(1, "SIZE", {"n": 2})
    with pytest.raises(ValueError, match="OFFSET.n < SIZE.n"):
        state.issue(2, "GO", {})
    state.issue(3, "SIZE", {"n": 3})
    assert state.issue(4, "GO", {})["values"]["OFFSET.n"] == 2
    assert str(inputs.shape["length"]) == "SIZE.n"
    assert str(inputs.shape["start"]) == "SHIFT.n"
    assert group.settings("size", "offset") == {"size": isa["SIZE"], "offset": isa["OFFSET"]}
    with pytest.raises(ValueError, match="distinct declared"):
        group.settings("other")
    with pytest.raises(ValueError, match="duplicate"):
        group.latch(Layout.OFFSET, "Ambiguous")
    with pytest.raises(TypeError, match="port"):
        group.latch(Layout.OFFSET, port="distance")
    Scan.setup = {"size": "OFFSET"}
    with pytest.raises(ValueError, match="once"):
        Scan(isa)


def test_window_copies_respect_partition_boundaries_and_row_width():
    from merlin.contracts.isa.access import LocalTiles, WindowCopies

    shape = WindowCopies(partitions=3)
    for row in range(24):
        for count in (1, 2, 4):
            tile = LocalTiles(row, min(6, 24 - row), 3, 24, 12)
            expected = {(i - j, j * 3) for i in range(row, row + tile.rows)
                        for j in range(count) if i % 8 >= j}
            actual = [(i, lane) for lo, hi, lane in shape.intervals(tile, count) for i in range(lo, hi)]
            assert sorted(actual) == sorted(expected)
    with pytest.raises(ValueError, match="single row"):
        list(shape.intervals(tile, 5))
    with pytest.raises(ValueError, match="equal depth"):
        list(WindowCopies(5).intervals(tile, 1))
    with pytest.raises(ValueError, match="positive"):
        WindowCopies(True)
