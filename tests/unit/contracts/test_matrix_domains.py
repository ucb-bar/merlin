"""A rectangular product with differently banked inputs and a four-lane array."""

import pytest

from merlin.contracts.controllers import (
    Matmul,
    PackedTable,
    PanelFormat,
    PanelRead,
    PitchedPlane,
    ProductStages,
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
    fields = SourceRegisters(rs1=packed(id=2, pitch=8))
    config = Form("mode", "select pitch", fields, {"bank": "id"})
    isa.instructions.append(Instruction("SET", Encoding.rocc, 0, [config]))
    for name, slot in (("FETCH", 3), ("FILL", 1), ("INITIAL", 2)):
        host = {"memory": "host", "stride": ["last", "mode", slot, "pitch"]}
        read = Form("read", "fetch", SourceRegisters(), {"cases": [{"reads": [host]}]})
        isa.instructions.append(Instruction(name, Encoding.rocc, slot, [read]))
    fmt = PanelFormat(n(2), n(3))
    left = PanelRead(v.input, via=LoadPort.resolve(isa, "FETCH"), format=fmt)
    right = PanelRead(v.weights, via=LoadPort.resolve(isa, "FILL"), format=fmt, trim=False)
    seed = PanelRead(v.initial, via=LoadPort.resolve(isa, "INITIAL"), format=fmt)
    loads = domain.loads(lhs=left, rhs=right, seed=seed)
    for key, role, pitch in (("FETCH", "lhs", 3), ("FILL", "rhs", 1), ("INITIAL", "out", 2)):
        operand, panel, _ = loads.ports[key]
        assert operand == role
        assert str(panel.pitch) == f"SET.mode.id{pitch}.pitch"
    assert [tile.axes for tile, _ in loads.bursts.ports.values()] == [(0, 2), (2, 1), (0, 1)]
    assert loads.ports["FILL"][1].trim is False
    with pytest.raises(ValueError, match="distinct load commands"):
        domain.loads(lhs=left, rhs=left)


@pytest.mark.parametrize(("stationary", "first"), [("lhs", 15), ("rhs", 35), ("out", 21)])
def test_one_projection_derives_all_stationary_counts(stationary, first):
    counts = domain.stationary(stationary, ProductStages("INIT", "USE", "REUSE"), enabled=v.execute).counts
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
