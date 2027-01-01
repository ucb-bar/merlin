"""Filter reuse on an independent raster with three pixel lanes and four output lanes."""

from dataclasses import replace

import pytest

from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.equations import Bytes, PairedRows
from merlin.contracts.isa.raster import FilterSweep, Raster, RasterProduct
from merlin.contracts.isa.spatial import FilterTile, SpatialTile
from merlin.contracts.isa.traversal import ProductStages


def test_raster_ports_and_axes_follow_the_named_sweep():
    v, n = Symbols(), Formula.constant
    output = Raster(SpatialTile(v.n, v.h, v.w, v.c), (v.height, v.width), Bytes(16), pixels=n(3), channels=n(4))
    kernel = FilterSweep(FilterTile(v.y, v.x, v.depth, v.c), (n(5), n(7), n(16)), Bytes(2), lanes=n(3))
    sweep = RasterProduct(output, kernel, v.image, v.mask, v.seed, v.sink, n(65536), n(8192))
    ports = {"activation": v.src, "weights": v.filter, "bias": v.add, "output": v.dst}
    axes = (v.count, v.rows, v.columns, v.channels)
    inputs = sweep.inputs(tile=axes, reduction=(v.a, v.b, v.k), strides={}, width=v.pitch, **ports)
    assert list(inputs.values) == ["width", "n", "h", "w", "c", "y", "x", "depth", "image", "mask", "seed", "sink"]
    assert str(inputs.shape["x"]) == "b" and str(inputs.addresses["mask"]) == "filter"
    with pytest.raises(ValueError, match="distinct"):
        sweep.inputs(tile=axes, reduction=(v.a, v.b, v.k), strides={}, depth=v.override, **ports)


def test_pitched_raster_and_independent_group_widths():
    v, n = Symbols(), Formula.constant
    output = Raster(SpatialTile(n(2), n(3), n(7), n(11)), (n(5), n(9)), Bytes(16), pixels=n(3), channels=n(4))
    kernel = FilterSweep(FilterTile(n(2), n(5), n(7), n(11)), (n(5), n(7), n(16)), Bytes(2), lanes=n(3))
    sweep = RasterProduct(output, kernel, v.image, v.mask, v.seed, v.sink, n(65536), n(8192))
    stages = ProductStages("Latch", "Start", "Reuse")
    equations, commands = sweep.stationary(
        stages,
        taps=(v.group, n(2)),
        load=("Load", v.step, n(8), v.bursts),
        seed=("Init", v.width, n(6)),
        groups=v.groups,
        products=v.products,
        remainder=v.edge,
        store="Send",
        configure="Bind",
    )
    spans = sweep.spans(v.h, v.w, n(2), n(2), vertical=(n(1), n(1)), horizontal=(n(2), n(1)))
    clipped = sweep.window(stride=n(2), dilation=n(2), vertical=(n(1), n(1)), horizontal=(n(2), n(1)))
    assert tuple(map(str, clipped.shape)) == ("image_rows", "image_columns")
    assert list(map(str, clipped.equations.values())) == list(map(str, spans.values()))
    with pytest.raises(ValueError, match="repeated"):
        sweep.spans(v.h, v.h, n(2), n(1), vertical=(n(0), n(0)), horizontal=(n(0), n(0)))
    values = {"image": 1024, "mask": 2048, "seed": 4096, "sink": 8192}

    def evaluate(expr):
        return Expr(str(expr), set(values))(values)

    for name, value in {**spans, **equations}.items():
        values[name] = evaluate(value)
    assert (values["h"], values["w"], values["edge"]) == (6, 19, 1)
    # Two batches, three rows, three pixel blocks. Each filter stays live for all 18 blocks.
    groups = 3 * 2 * 3 * 3
    assert {name: evaluate(expr) for name, expr in commands.items()} == {
        "Load": 60,
        "Init": 36,
        "Latch": 18 * groups,
        "Start": groups,
        "Reuse": 17 * groups,
        "Send": 54,
        "Bind": 3,
    }
    loads = sweep.read(
        (v.h, v.w),
        (n(8), n(20), n(9)),
        contiguous=n(1),
        depthwise=n(1),
        outputs=n(8),
        bias_bytes=Bytes(4),
        use_bias=n(0),
    )
    image, dense, diagonal, bias = loads["regions"]
    assert evaluate(loads["requires"]) and evaluate(image["requires"])
    assert [evaluate(r["when"]) for r in (image, dense, diagonal, bias)] == [1, 0, 1, 0]
    assert evaluate(image["row_bytes"]) == 14
    assert evaluate(diagonal["row_bytes"]) == 16
    port = PairedRows(split=n(1), width=Bytes(4), pitch=Bytes(32), offset=Bytes(16), second_when=n(1))
    result = sweep.write(port, remainder=v.edge, requires=n(1))
    assert evaluate(result["requires"]) and evaluate(result["when"])
    assert evaluate(result["regions"][1]["rows"]) == 1
    values.update(image=0, seed=0, mask=0, sink=0)
    assert not evaluate(sweep.configured) and evaluate(commands["Bind"]) == 0
    assert not evaluate(result["when"])
    with pytest.raises(ValueError, match="filter outputs"):
        replace(sweep, filters=replace(kernel, tile=replace(kernel.tile, outputs=n(12))))
    with pytest.raises(ValueError, match="distinct raster"):
        replace(sweep, output=v.mask)
