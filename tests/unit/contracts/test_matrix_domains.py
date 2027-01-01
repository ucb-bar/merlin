"""A rectangular product with differently banked inputs and a four-lane array."""

from dataclasses import replace

import pytest

from merlin.contracts.controllers import (
    ElementWidths,
    Matmul,
    MatrixLayout,
    PackedPanel,
    PackedTable,
    PanelFormat,
    PanelRead,
    PitchedPlane,
    ProductStages,
    Rows,
    ScalePlane,
)
from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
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


def test_named_panel_roles_follow_the_operand_projection_and_the_selected_bank():
    class Encoding:
        rocc = word(0x0B)

    isa = InstructionCatalog(encoding=Encoding())
    fields = SourceRegisters(rs1=packed(id=2, pitch=8, compact=1))
    config = Form("mode", "select pitch", fields, {"bank": "id"})
    isa.instructions.append(Instruction("SET", Encoding.rocc, 0, [config]))
    for name, slot in (("FETCH", 3), ("FILL", 1), ("INITIAL", 2)):
        host = {"memory": "host", "stride": ["last", "mode", slot, "pitch"]}
        read = Form("read", "fetch", SourceRegisters(), {"cases": [{"reads": [host]}]})
        isa.instructions.append(Instruction(name, Encoding.rocc, slot, [read]))
    fmt = PanelFormat(n(2), n(3))
    fetch, fill, initial = (LoadPort.resolve(isa, name) for name in ("FETCH", "FILL", "INITIAL"))
    left = PackedPanel(v.input, fmt).via(fetch)
    right = PackedPanel(v.weights, fmt).via(fill, trim=False)
    seed = PanelRead(v.initial, via=initial, format=fmt)
    tiles = domain.paired(rows=v.dual, columns=v.packed, columns_per_unit=3, address_limit=n(65536))
    result = domain.output(v.result, tiles)
    product = result.write(left @ right + seed)
    assert str(product.output.base) == "result"
    with pytest.raises(ValueError, match="matrix axes"):
        replace(domain, m=v.other).output(v.result, tiles)
    loads = product.loads
    with pytest.raises(ValueError, match="declare the matrix operands once"):
        domain.loads(left @ right, seed=seed)
    for key, role, pitch in (("FETCH", "lhs", 3), ("FILL", "rhs", 1), ("INITIAL", "out", 2)):
        operand, panel, _ = loads.ports[key]
        assert operand == role
        assert str(panel.pitch) == f"SET.mode.id{pitch}.pitch"
    assert [tile.axes for tile, _ in loads.bursts.ports.values()] == [(0, 2), (2, 1), (0, 1)]
    assert loads.ports["FILL"][1].trim is False
    with pytest.raises(ValueError, match="distinct load commands"):
        domain.loads(lhs=left, rhs=left)

    widths = ElementWidths(16, 64)
    grid = MatrixLayout(
        widths=widths, tile=4, offset_bits=16, burst_bytes=64,
        bounds={"y": v.rows, "x": v.cols, "depth": v.inner}, padding=domain.tails,
    )
    x = grid.input("X", v.src, v.dx, v.skip_x).via(fetch)
    y = grid.input("Y", v.weights, v.dy, v.skip_y).via(fill, trim=False)
    z = grid.input("Z", v.initial, v.dz, v.skip_z, narrow_when="compact")
    out = grid.output("R", v.dest, v.dr, v.skip_r).via(v.pitch, full=v.wide)
    product = out.write(x @ y + z.via(initial, spacing=widths.narrow_if(v.packed)))
    assert product.lhs.element == 2 and not product.rhs.trim
    assert str(product.seed.element) == str(widths.narrow_if(v.SET.mode.id2.compact))
    assert str(product.seed.spacing) == str(widths.narrow_if(v.packed))
    assert evaluate(product.result.element, wide=1) == 8
    other = replace(grid, tile=8)
    with pytest.raises(ValueError, match="same grid"):
        out.write(x @ other.input("Y", v.weights, v.dy, v.skip_y).via(fill))
    with pytest.raises(ValueError, match="one-bit control"):
        grid.input("Z", v.src, v.dz, v.skip_z, narrow_when="pitch").via(initial)


@pytest.mark.parametrize(("stationary", "first"), [("lhs", 15), ("rhs", 35), ("out", 21)])
def test_one_projection_derives_all_stationary_counts(stationary, first):
    grid = replace(domain, stationary=stationary)
    counts = grid.issue(ProductStages("INIT", "USE", "REUSE"), enabled=v.execute).counts
    panels = grid.resident("cache", left_base=v.begin, right_end=v.limit)
    left, right = panels.reads(requires=v.ready)
    assert panels.ports == {"left_base": "begin", "right_end": "limit"}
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
    port = PitchedPlane(bits("addr", 9, 0), bits("jump", 5, 0), bits("count", 2, 0))
    planes = groups.planes(
        port,
        rows=v.rows,
        beat_bytes=4,
        lhs=ScalePlane("input", v.a, shift=n(0), when=v.take),
        rhs=ScalePlane("weights", v.b, shift=n(1), when=v.take),
    )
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
