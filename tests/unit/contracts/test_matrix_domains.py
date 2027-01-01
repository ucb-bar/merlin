"""A rectangular product with differently banked inputs and a four-lane array."""

from dataclasses import replace

import pytest

from merlin.contracts.controllers import (
    ElementWidths,
    Matmul,
    MatrixLayout,
    PackedTable,
    PanelFormat,
    PanelRead,
    PitchedPlane,
    ProductStages,
    Rows,
)
from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.matrix import ScalePort
from merlin.contracts.isa.operands import InstructionCase, Tile, last
from merlin.contracts.isa.projections import LoadPort
from merlin.contracts.isa.rocc import (
    Form,
    Instruction,
    InstructionCatalog,
    SourceRegisters,
    bits,
    packed,
    word,
)

v = Symbols()
n = Formula.constant
domain = Matmul(v.y, v.x, v.depth, tile=n(4), offset_limit=n(65536))


def evaluate(expr, **values):
    return Expr(str(expr), set(values))(values)


def load_ports():
    """Three loads in separate configuration banks."""
    class Encoding:
        rocc = word(0x0B)

    isa = InstructionCatalog(encoding=Encoding())
    fields = SourceRegisters(rs1=packed(id=2, pitch=8, compact=1))
    config = Form("mode", "select pitch", fields, cases=(InstructionCase([]),), bank="id")
    isa.instructions.append(Instruction("SET", Encoding.rocc, 0, [config]))
    for name, slot in (("FETCH", 3), ("FILL", 1), ("INITIAL", 2)):
        copy = InstructionCase([])
        copy.write(Tile("local"), Tile("host", stride=last.mode[slot].pitch))
        read = Form("read", "fetch", SourceRegisters(), cases=(copy,))
        isa.instructions.append(Instruction(name, Encoding.rocc, slot, [read]))
    return [LoadPort.banks(isa, name)[0] for name in ("FETCH", "FILL", "INITIAL")]


def test_named_panel_roles_follow_the_operand_projection_and_the_selected_bank():
    fmt = PanelFormat(n(2), n(3))
    fetch, fill, initial = load_ports()
    left = PanelRead(v.input, fetch, fmt)
    right = PanelRead(v.weights, fill, fmt, trim=False)
    seed = PanelRead(v.initial, via=initial, format=fmt)
    tiles = domain.paired(rows=v.dual, columns=v.packed, columns_per_unit=3, address_limit=n(65536))
    result = domain.output(v.result, tiles)
    product = result.write(left @ right + seed)
    assert str(product.output.base) == "result"
    with pytest.raises(ValueError, match="matrix axes"):
        replace(domain, m=v.other).output(v.result, tiles)
    loads = product.loads
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        domain.loads(left @ right, seed=seed)
    for key, role, pitch in (("FETCH", "lhs", 3), ("FILL", "rhs", 1), ("INITIAL", "out", 2)):
        operand, panel, _ = loads.ports[key]
        assert operand == role
        assert str(panel.pitch) == f"SET.mode.id{pitch}.pitch"
    assert [tile.axes for tile, _ in loads.bursts.ports.values()] == [(0, 2), (2, 1), (0, 1)]
    assert loads.ports["FILL"][1].trim is False
    with pytest.raises(ValueError, match="distinct load commands"):
        domain.loads(left @ left)

    widths = ElementWidths(16, 64)
    grid = MatrixLayout(
        widths=widths, tile=4, offset_bits=16, burst_bytes=64,
        bounds={"y": v.rows, "x": v.cols, "depth": v.inner}, padding=domain.tails,
    )
    read_x, read_y, read_z = grid.loads((fetch, fill, initial))
    x = read_x("X", (v.src, v.dx), v.skip_x)
    y = read_y("Y", (v.weights, v.dy), v.skip_y, trim=False)
    z = read_z("Z", (v.initial, v.dz), v.skip_z, narrow_when="compact", spacing=widths.narrow_if(v.packed))
    out = grid.output("R", (v.dest, v.dr), v.skip_r, pitch=v.pitch, full=v.wide)
    product = out.write(x @ y + z)
    assert product.equation.lhs.element == 2 and not product.equation.rhs.trim
    assert str(product.equation.seed.element) == str(widths.narrow_if(v.SET.mode.id2.compact))
    assert str(product.equation.seed.spacing) == str(widths.narrow_if(v.packed))
    assert evaluate(product.result.element, wide=1) == 8
    other = replace(grid, tile=8)
    with pytest.raises(ValueError, match="same grid"):
        other_y, = other.loads((fill,))
        out.write(x @ other_y("Y", (v.weights, v.dy), v.skip_y))
    with pytest.raises(ValueError, match="one-bit control"):
        read_z("Z", (v.src, v.dz), v.skip_z, narrow_when="pitch")


@pytest.mark.parametrize(("stationary", "first"), [("lhs", 15), ("rhs", 35), ("out", 21)])
def test_one_projection_derives_all_stationary_counts(stationary, first):
    grid = replace(domain, stationary=stationary)
    counts = grid.issue(ProductStages("INIT", "USE", "REUSE"), enabled=v.execute).counts
    panels = grid.resident("cache", left_base=v.begin, right_end=v.limit)
    left, right = panels.reads(requires=v.ready)
    assert tuple(map(str, panels.endpoints)) == ("begin", "limit")
    assert list(panels.bind(v.ptr, v.limit_reg)) == ["begin", "limit"]
    with pytest.raises(ValueError, match="repeated controller"):
        grid.resident("cache", left_base=v.begin, right_end=v.begin)
    out = grid.write("cache", start=Rows(42), per_tile=n(8), when=v.store, requires=v.ready)
    assert str(left.visits) == ("1" if stationary == "lhs" else "x")
    assert str(right.visits) == ("1" if stationary == "rhs" else "y")
    assert evaluate(right.start.value, limit=256, x=7, depth=5) == 116
    assert evaluate(out.count.value, x=7, y=3) == 168
    with pytest.raises(ValueError, match="one row start"):
        grid.read("rhs", "cache", start=Rows(1), end=Rows(2), requires=v.ready)
    with pytest.raises(ValueError, match="stationary operand"):
        domain.read("lhs", "cache", start=Rows(0), requires=v.ready)
    for enabled in (0, 1):
        actual = [evaluate(expr, y=3, x=7, depth=5, execute=enabled) for expr in counts.values()]
        assert actual == [enabled * value for value in (105, first, 105 - first)]


def test_reduction_groups_keep_dma_minimum_out_of_codebook_repetitions():
    groups = domain.grouped_along(v.depth, elements=n(16), step=v.tiles)
    assert evaluate(groups.constants["tiles"]) == 4
    port = PitchedPlane(bits("addr", 9, 0), bits("jump", 5, 0), bits("count", 2, 0), beat_bytes=4)
    scales = ScalePort("SCALES", groups, port, v.rows)
    planes = scales.read({
        "input": scales(v.a, shift=n(0), when=v.take), "weights": scales(v.b, shift=n(1), when=v.take),
    })
    for depth in range(36):
        env = {"depth": depth, "tiles": 4, "y": 3, "x": 7, "a": 16, "a_stride": 4, "b": 64, "b_stride": 0}
        for name, expr in planes.equations.items():
            env[name] = evaluate(expr, **env)
        assert evaluate(groups.complete, **env) == depth // 4
        assert env["rows"] == max(1, (depth // 4) % 8)
        assert (env["a_row"], env["b_row"]) == (12, 56)
        assert evaluate(planes.requests[1].transfer.stride.value, **env) == 56
        for request in planes.requests:
            assert evaluate(request.requires, **env) == (depth < 32)
    with pytest.raises(ValueError, match="reduction axis"):
        domain.grouped_along(v.x, elements=n(16), step=v.tiles)
    with pytest.raises(ValueError, match="repeated"):
        Matmul(v.y, v.y, v.depth, tile=n(4), offset_limit=n(1024))


def test_packed_buffer_counts_rounded_beats_and_field_domains():
    # Five native tables of three bytes. Only three four-byte transfers fit.
    table = PackedTable(entries=8, beat_bytes=4, count_bits=6, null_disables=True).buffer(tables=5, entry_bits=3)
    request = table.request("index", v.addr, v.tables, 3)
    assert evaluate(request.requires, tables=4)
    assert not evaluate(request.requires, tables=5)
    with pytest.raises(ValueError, match="nonnegative"):
        table.buffer(tables=-1, entry_bits=3)
    spec = bits("size", 3, 0, minimum=1, maximum=11)
    assert [evaluate(spec.fits(v.size), size=k) for k in range(16)] == [spec.accepts(k, xlen=64) for k in range(16)]


def test_a_product_requests_the_scales_and_tables_its_inputs_carry():
    grid = replace(domain, stationary="rhs")
    groups = grid.grouped_along(v.depth, elements=n(16), step=v.tiles)
    port = PitchedPlane(bits("addr", 9, 0), bits("jump", 5, 0), bits("count", 2, 0), beat_bytes=4)
    scales = ScalePort("SCALES", groups, port, v.rows)
    table = PackedTable(command="TABLE", entries=8, beat_bytes=4, count_bits=6, null_disables=True).buffer(
        tables=5, entry_bits=3)
    with pytest.raises(ValueError, match="null-address"):
        replace(table, null_disables=False).at("codebook", v.book, books=v.books, bits=n(3))

    fetch, fill, _ = load_ports()

    def product(lhs_scales, rhs_scales, lhs_table=None):
        a = PanelRead(v.a, fetch, PanelFormat(n(2), n(3)), scales=lhs_scales, table=lhs_table)
        b = PanelRead(v.b, fill, PanelFormat(n(2), n(3)), scales=rhs_scales)
        tiles = grid.paired(rows=v.p, columns=v.q, columns_per_unit=2, address_limit=v.limit)
        return grid.output(v.c, tiles).write(a @ b)

    left, right = (scales(x, shift=n(0), when=v.take) for x in (v.left, v.right))
    book = table.at("codebook", v.book, books=v.books, bits=n(3))
    both = product(left, right, book)
    assert [str(x) for x in both.side_addresses] == ["book", "left", "right"]
    assert {"SCALES", "TABLE"} <= set(both.fetch(requires=()).counts)
    assert not {"SCALES", "TABLE"} & set(product(None, None).fetch(requires=()).counts)
    with pytest.raises(ValueError, match="both inputs through one port"):
        product(left, None).fetch(requires=())
    with pytest.raises(ValueError, match="both inputs through one port"):
        _ = product(left, replace(scales, command="OTHER")(v.right, shift=n(0), when=v.take)).scales
    with pytest.raises(ValueError, match="starts from zero"):
        _ = both.seed


def test_the_product_setting_is_the_one_instruction_whose_fields_select_it():
    isa = InstructionCatalog()
    with pytest.raises(ValueError, match="one setting"):
        isa.product_setting("LAUNCH")
    fields = SourceRegisters(rs1=packed(kind=2))
    for name in ("SET", "ALSO"):
        isa.instructions.append(Instruction(name, word(0x0B), 0, [Form("mode", "select", fields, cases=(InstructionCase([]),))]))
    isa.issue.entries["LAUNCH", None] = {"reductions": {"select": [["last", "mode", "kind"]]}}
    with pytest.raises(ValueError, match="one setting"):
        isa.product_setting("LAUNCH")
    del isa.instructions[1]
    assert isa.product_setting("LAUNCH").name == "SET"
