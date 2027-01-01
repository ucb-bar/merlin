"""Executable cross-checks for projections, port traffic and controller declarations."""

from dataclasses import replace
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.contracts.authored import load_target
from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.effect_memory import footprints
from merlin.contracts.isa.effects import _record, footprint
from merlin.contracts.isa.equations import Address, Bytes, Rows, Window
from merlin.contracts.isa.traversal import ProductStages, TileGrid
from merlin.contracts.iteration import MATMUL, Contraction


def accessed(regions, env):
    design = SimpleNamespace(software={"configuration": {}}, configuration={}, numerics={"formats": {}})
    layouts = {"copy": SimpleNamespace(fields=[], registers={})}
    doc = _record({"copy": footprint(*regions)})
    compiled = footprints(doc, layouts, set(layouts), design, names=set(env))
    observed = compiled["copy"].evaluate(env, 0xffffffff)
    assert "unbounded" not in observed, observed
    return {i for a, b in observed["ranges"] for i in range(a, b)}


def test_batched_contraction():
    projection = Contraction(("b", "x", "r", "y"), "r", ("b", "r", "x"), ("y", "r"), ("x", "b", "y"))
    domain = projection.bind(2, 3, 4, 5)
    assert domain.shape("out") == (3, 2, 5)
    assert domain.shape("lhs") == (2, 4, 3)
    visits = list(product(range(2), range(3), range(4), range(5)))
    assert domain.volume() == len(visits)
    assert domain.volume("rhs") == len({(y, r) for b, x, r, y in visits})
    assert domain.reuse("rhs") == sum(y == r == 0 for b, x, r, y in visits)
    dot = Contraction(("r",), "r", ("r",), ("r",), ()).bind(7)
    assert dot.volume("out") == 1 and dot.reuse("out") == 7


def test_invalid_projections_and_dimensions():
    with pytest.raises(ValueError, match="distinct"):
        Contraction(("x", "k"), "k", ("x", "x"), ("k",), ("x",))
    with pytest.raises(ValueError, match="reduction"):
        Contraction(("x", "k"), "k", ("x",), ("k",), ("x",))
    with pytest.raises(ValueError, match="free"):
        Contraction(("x", "k"), "k", ("x", "k"), ("k",), ("k",))
    with pytest.raises(ValueError, match="loop axes"):
        Contraction(("x", "k"), "k", ("z", "k"), ("k",), ("x",))
    for dims in ((1, 2), (3, 0, 4), (2, 3, True), (1, Rows(3), 4)):
        with pytest.raises(ValueError):
            MATMUL.bind(*dims)
    with pytest.raises(ValueError, match="physical extent"):
        Window((2, 4), (3,), Bytes(1))
    with pytest.raises(TypeError):
        Window((2, 4), (5,), Rows(1))


@pytest.mark.parametrize("rank", range(1, 6))
def test_padded_window_against_element_addresses(rank):
    shape = (2, 3, 2, 1, 3)[:rank]
    inner = (5, 4, 2, 7)[:rank - 1]
    box = Window(shape, inner, Bytes(2))
    offsets = {sum(x * prod(inner[i:]) for i, x in enumerate(coord)) * 2
               for coord in product(*(range(n) for n in shape))}
    assert box.last.value == max(offsets)
    expected = {100 + x + b for x in offsets for b in range(2)}
    assert accessed([box.transfer("image", Address(100)).record()], {}) == expected


@pytest.mark.parametrize("role, extents", [("lhs", (9, 6)), ("rhs", (6, 17)), ("out", (9, 17))])
@pytest.mark.parametrize("transpose, trim", list(product((False, True), repeat=2)))
def test_tiled_port_against_independent_request_walk(role, extents, transpose, trim):
    v = Symbols()
    grid = TileGrid(MATMUL.bind(v.m, v.n, v.k), (v.pm, v.pn, v.pk), v.tile, 65536)
    port = grid.port(role, "test", Address(100), stride=v.stride, pitch=Bytes(64), element=Bytes(2),
                     when=v.enabled, transpose=v.transpose, trim=trim)
    env = {"m": 3, "n": 5, "k": 2, "pm": 3, "pn": 3, "pk": 2, "tile": 4, "stride": 32, "enabled": 1, "transpose": int(transpose)}
    rows, cols = reversed(extents) if transpose else extents
    if not trim:
        rows = len(range(0, rows, 4)) * 4
    for limit in (1, 2, 4, 8):
        burst = port.burst(limit)
        requests = Expr(str(port.requests(burst)), set(env))
        starts = list(product(range(0, rows, 4), range(0, cols, limit * 4)))
        assert requests(env) == len(starts)
        expected = {100 + 64 * i + j for i in range(rows) for j in range(2 * cols)}
        assert accessed(port.regions(burst), env) == expected
        off = dict(env, enabled=0)
        assert requests(off) == 0 and not accessed(port.regions(burst), off)


def test_invalid_grid_and_bursts():
    v = Symbols()
    with pytest.raises(ValueError, match="tail"):
        TileGrid(MATMUL.bind(v.m, v.n, v.k), (v.p,), v.tile, 64)
    grid = TileGrid(MATMUL.bind(v.m, v.n, v.k), (v.a, v.b, v.c), Formula.constant(8), 64)
    port = grid.port("lhs", "x", Address(0), stride=v.step, pitch=Bytes(1), element=Bytes(1), when=v.enabled)
    with pytest.raises(ValueError, match="burst"):
        port.requests(0)


def test_row_storage_requires_physical_packing():
    domain = MATMUL.bind(9, 11, 17)
    assert domain.buffer("lhs", "bytes", "local", elements_per_row=16).rows == 18
    assert domain.buffer("lhs", "packed", "local", elements_per_row=32).rows == 9
    assert domain.buffer("rhs", "weights", "local", elements_per_row=8).rows == 34
    with pytest.raises(ValueError, match="elements"):
        domain.buffer("rhs", "weights", "local", elements_per_row=0)


@pytest.mark.parametrize("name", ["atlas", "gemmini", "mx_gemmini"])
def test_real_units_and_timing_boundaries(name):
    target = load_target(Path(__file__).parents[3] / "examples/designs" / name / "spec")
    assert target.dot
    for unit in target.dot:
        m, n, k = unit.tile
        assert unit.domain.volume() == m * n * k
        assert unit.tile_shape("rhs") == (k, n)
        if unit.tracker is None:
            with pytest.raises(ValueError, match="no declared product timing"):
                unit.product_issue("first", 0)
            continue
        timing = unit.tracker
        first = unit.product_issue("first", 0)
        with pytest.raises(ValueError, match="rows is busy"):
            target.place((first, unit.product_issue("early", timing.last_row_launch)), ())
        target.place((first, unit.product_issue("next", timing.last_row_launch + 1)), ())
        # A one-entry variant stalls even when the row port is available.
        limited = replace(unit, tracker=replace(timing, tracker_depth=1))
        variant = replace(target, compute=replace(target.compute, matrix=(limited,)))
        with pytest.raises(ValueError, match="tracker is busy"):
            variant.place((first, limited.product_issue("blocked", timing.last_result_cycles - 1)), ())
        variant.place((first, limited.product_issue("free", timing.last_result_cycles)), ())
        with pytest.raises(ValueError, match="completion"):
            variant.place((first, limited.product_issue("use", timing.last_result_cycles, after=("first",))), ())
        variant.place((first, limited.product_issue("use", first.completion, after=("first",))), ())


def test_product_stage_counts():
    v = Symbols()
    domain = MATMUL.bind(v.rows, v.cols, v.depth)
    stages = ProductStages("prepare", "replace", "continue_product")
    with pytest.raises(ValueError, match="distinct"):
        ProductStages("update", "update", "next")
    for rows, enabled in product((1, 3), (0, 1)):
        env = {"rows": rows, "cols": 4, "depth": 2, "enabled": enabled}
        counts = stages.stationary(domain, "rhs", enabled=v.enabled)
        observed = [Expr(str(counts[key]), set(env))(env) for key in stages.order]
        assert observed == [enabled * rows * 8, enabled * 8, enabled * (rows - 1) * 8]
        uniform = stages.stationary(domain, "rhs")
        counted = stages.counted(domain.volume(), domain.volume("rhs"))
        for key in stages.order:
            assert Expr(str(uniform[key]), set(env))(env) == Expr(str(counted[key]), set(env))(env)


def test_renamed_mapping_and_bad_expression_inputs():
    mapping = Contraction.matmul("batch", "feature", "channel").record()
    assert Contraction.read_matmul(mapping).bind(8, 9, 10).shape("lhs") == (8, 10)
    with pytest.raises(ValueError, match="index mapping"):
        Contraction.read_matmul({**mapping, "rhs": ["feature", "channel"]})
    with pytest.raises(ValueError, match="argument count"):
        Expr("bits(1, 2)", set())
    with pytest.raises(ValueError, match="integer literal"):
        Expr(True, set())


def test_resource_reservations_are_checked_together():
    from merlin.contracts.hardware.schedule import Issue, Reservation, Resource, place

    resources = (Resource("rows"), Resource("pipe", capacity=2))
    for claim in (Reservation("pipe", 0), Reservation("pipe", 6), Reservation("missing", 1), Reservation("rows", 1)):
        issue = Issue("a", "rows", 0, 1, 5, also=(claim,))
        with pytest.raises(ValueError, match="reservation"):
            place({}, resources, [issue], [])
