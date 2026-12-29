"""Small independent hardware declarations test the shared authoring primitives."""

from dataclasses import replace
from itertools import product

import pytest

from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.projections import BlockOutputs
from merlin.contracts.isa.registers import VectorTransfer
from merlin.contracts.isa.spatial import WindowAxis
from merlin.contracts.isa.traffic import Traffic
from merlin.contracts.isa.traversal import Launches
from merlin.contracts.numerics.blocks import BlockScale, PackedLayout

v = Symbols()


def test_command_views_keep_missing_and_empty_effects_distinct():
    isa = [{"id": name} for name in ("GET", "WAIT", "PUT")]
    port = Traffic(isa, {"read": "GET"})
    port.add("load", "read", reads={"bytes": 12})
    port.add("sync", "WAIT", local={})
    port.add("store", "PUT", writes={"bytes": 8})
    views = port.views(Launches({}, {}))
    assert views["effects"] == {"WAIT": {}}
    assert views["reads"] == {"read": {"bytes": 12}}
    assert views["writes"] == {"PUT": {"bytes": 8}}
    for name in ("GET", "MISSING"):
        with pytest.raises(ValueError, match="unknown or repeated"):
            port.add("load", name)


def test_selector_inference_checks_missing_minterms():
    variants = tuple(
        {
            "when": [(["this", "dense"], dense), (["this", "tile"], tile)],
            "block": {"packing": 1 + dense, "tile": 4 if tile else None, "row_step": 4},
        }
        for dense, tile in product((False, True), repeat=2)
    )
    block = BlockOutputs(v.x, v.y, v.scale, v.m, v.n, 8, 1, 32, variants)
    args = {"memory": "ram", "group": v.group, "width": v.width, "input_bytes": v.size}
    effect = block.local(**args)
    rows = Expr(str(effect["writes"][0]["rows"]), {"m", "n", "width", "dense"})
    assert [rows({"m": 4, "n": 8, "width": 4, "dense": i}) for i in (0, 1)] == [8, 4]
    with pytest.raises(ValueError, match="guard"):
        replace(block, variants=variants[1:]).local(**args)
    with pytest.raises(ValueError, match="Boolean"):
        BlockOutputs.from_command(
            [
                {
                    "id": "PACK",
                    "cases": variants,
                    "registers": [
                        {
                            "fields": [
                                {"name": "dense", "width": 2, "step": 1},
                                {"name": "tile", "width": 1, "step": 1},
                            ]
                        }
                    ],
                }
            ],
            "PACK",
            elements=8,
        )


def test_interleaved_storage_and_shared_exponent():
    packed = PackedLayout(activation="rows", weight="columns")
    assert packed.offset("activation", 3, 4, pitch=9, density=2) == (13, 4)
    assert packed.offset("weight", 3, 4, pitch=9, density=2) == (29, 0)
    with pytest.raises(ValueError, match="outside"):
        packed.offset("activation", 0, 9, pitch=9, density=2)
    scale = BlockScale(elements=3, bias=7, minimum_absmax=0.125, nonfinite_code=15)
    assert scale.encode([0, -9, 1]) == 10
    assert scale.decode_finite(10) == 8
    assert scale.encode([1, float("inf"), 0]) == 15
    with pytest.raises(ValueError, match="finite"):
        scale.decode_finite(15)


def test_window_visits_nonzero_taps_in_an_expanded_image():
    window = WindowAxis(v.outputs, v.taps, v.pad, v.tail)
    count = Expr(str(window.active_taps(v.expanded)), {"outputs", "taps", "pad", "expanded"})
    for taps, pad in product(range(1, 8), range(4)):
        expected = sum((i - pad) % 2 == 0 for i in range(taps))
        assert count({"outputs": 1, "taps": taps, "pad": pad, "expanded": 1}) == expected
        assert count({"outputs": 2, "taps": taps, "pad": pad, "expanded": 1}) == taps
    with pytest.raises(ValueError, match="lanes"):
        window.equal_parity_groups(0)


def test_aligned_rows_must_fit_one_bank():
    port = VectorTransfer(
        memory="lines", row=v.start, rows=v.count, row_bytes=v.width, capacity=v.capacity, bank_rows=v.bank
    )
    effects = {"FETCH": {}, "SEND": {}}
    port.bind(effects, load="FETCH", store="SEND")
    fits = Expr(str(effects["FETCH"]["requires"]), {"start", "count", "capacity", "bank"})
    assert [fits({"start": i, "count": 4, "capacity": 18, "bank": 6}) for i in (0, 1, 4, 8, 12, 16)] == [
        1,
        0,
        0,
        1,
        1,
        0,
    ]
    with pytest.raises(ValueError, match="distinct"):
        port.bind(effects, load="SEND", store="SEND")
