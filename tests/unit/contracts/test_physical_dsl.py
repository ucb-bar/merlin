"""A small independent array and negative examples for the physical DSL."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.contracts.formulas import Symbols, negate
from merlin.contracts.hardware.storage import SRAM, BankedMemory
from merlin.contracts.isa.dma_effects import AlignedDMA
from merlin.contracts.isa.effects import bind_controls
from merlin.contracts.isa.equations import (
    Address,
    Axis,
    BeatAxis,
    Bytes,
    LoopInputs,
    PairedRows,
    walk,
)
from merlin.contracts.isa.projections import BlockOutputs
from merlin.contracts.isa.traversal import Launch, Launches, ProductStages
from merlin.contracts.numerics.lanes import LaneOps
from merlin.contracts.programming import Memory

v = Symbols()


def test_views_share_the_same_store():
    ram = BankedMemory.from_lanes(1024, 4, 32, 4, rtl="ram")
    assert ram.row_slice(unit_bytes=4) == (2, 6)
    with pytest.raises(ValueError, match="power of two"):
        SRAM(96, None, 12, "array").row_slice(unit_bytes=4)
    assert (ram.rows, ram.bank_rows, ram.address_bits) == (64, 16, 6)
    assert Memory.view("halves", ram, format="half", bits=16).row_elements == 8
    with pytest.raises(ValueError, match="lane width"):
        ram.lanes(6)
    with pytest.raises(ValueError, match="address units"):
        Memory.view("bad", ram, format="half", bits=16, unit_bytes=3)
    unpartitioned = SRAM(1024, banks=None, row_bytes=16, rtl="cache")
    with pytest.raises(ValueError, match="partition"):
        Memory.view(
            "cache",
            unpartitioned,
            format="byte",
            bits=8,
            bank_mapping="contiguous_rows",
        )
    with pytest.raises(ValueError, match="partition"):
        _ = unpartitioned.bank_rows


def test_launch_binds_actual_settings_and_keeps_effects_with_owner():
    stages = ProductStages("setup", "first", "next")
    start = {
        "kind": "launch",
        "configured_by": ["RANGE"],
        "slots": 3,
        "resets": {"RANGE": 0},
    }
    controls = [
        {"id": name, "hw_ctrl": True, "payloads": [{}]} for name in ("GO", "RANGE")
    ]
    read = walk("stream", v.base, Axis(v.n, Bytes(16)), width=Bytes(4))
    loop = Launch(
        source="scanner",
        inputs=LoopInputs(shape={"n": v.RANGE.length}),
        reads={"regions": [read]},
        writes={},
        when=v.n > 0,
        counts=stages.uniform(v.n, v.k),
        overwrites={},
        equations=({"k": v.RANGE.steps},),
    )
    ports = Launches.bind({"GO": start}, stages, GO=loop)
    assert bind_controls(controls, ports.expansions) == ["RANGE"]
    assert ports.expansions["GO"]["slots"] == 3
    assert ports.reads()["GO"]["regions"][0]["row_stride"] == 16
    with pytest.raises(ValueError, match="redefine"):
        replace(loop, equations=({"n": v.other},)).expansion(start, stages)
    with pytest.raises(ValueError, match="duplicate"):
        ports.writes(GO={})
    with pytest.raises(ValueError, match="settings"):
        bind_controls(
            controls, {"GO": loop.expansion(dict(start, configured_by=[]), stages)}
        )


def test_partial_beats_and_tail():
    port = PairedRows(
        split=v.split,
        width=Bytes(8),
        pitch=Bytes(32),
        offset=Bytes(16),
        second_when=v.enabled,
    )
    axis = BeatAxis(v.cols, Bytes(8), complete=v.full)
    blocks = {
        "block": Axis(v.n, Bytes(256)),
        "rows": v.height,
        "tail": "tail",
        "tail_rows": v.rem,
    }
    first, last, second, final = port.blocks("image", v.ptr, **blocks, inner=(axis,))
    assert str(first["repeat"][1][0]) == "cols"
    assert str(second["repeat"][1][0]) == "full"
    assert str(last["address"]) == "ptr + n * 256"
    assert str(final["address"]) == "ptr + n * 256 + 16"
    with pytest.raises(TypeError, match="byte pitch"):
        Axis(3, Address(16))
    with pytest.raises(TypeError, match="common"):
        port.blocks("image", v.ptr, **dict(blocks, block=axis))


def test_packed_mode_requires_an_exact_truth_table():
    variants = tuple(
        {
            "when": [(["this", "small"], flag), (["this", "tile"], False)],
            "block": {"packing": 1 + flag, "tile": None, "row_step": 8},
        }
        for flag in (False, True)
    )
    block = BlockOutputs(v.x, v.codes, v.scale, v.h, v.w, 8, 4, 64, variants)
    args = {
        "memory": "ram",
        "group": v.group,
        "width": v.width,
        "input_bytes": v.bytes,
        "packed_by": (v.small,),
        "tiled": v.tile,
        "guards": (negate(v.tile),),
    }
    assert str(block.paired_rows(**args)["writes"][0]["row"]) == "codes"
    with pytest.raises(ValueError, match="guard"):
        replace(block, variants=variants[:1]).paired_rows(**args)
    with pytest.raises(ValueError, match="packing"):
        block.paired_rows(**dict(args, packed_by=(negate(v.small),)))
    with pytest.raises(ValueError, match="positive beat"):
        block.aligned_scales(v.group, beat=0)


def test_lane_selection_and_wait_are_unambiguous():
    class Catalog(dict):
        def build(self):
            return [
                {
                    "id": name,
                    "cases": [
                        {"when": [], "op": "mul", "numerical": {"rule": "scale"}}
                    ],
                }
                for name in self
            ]

    isa = Catalog(A=SimpleNamespace(name="A"), B=SimpleNamespace(name="B"))
    ops = LaneOps.select(isa, ("A",))
    assert ops.mappings("scale", width=7, rows=2)["scale"]["instruction"] == {"id": "A"}
    with pytest.raises(ValueError, match="ambiguous"):
        LaneOps.select(isa, ("A", "B"))

    def port(*whens):
        rows = [{"when": when, "op": "mul", "identity": None, "numerical": {"rule": "scale"}} for when in whens]
        form = {"id": "V", "payloads": [{"name": "v", "cases": rows}]}
        return LaneOps.ports(SimpleNamespace(build=lambda: [form]), "V", rows="n").bindings["scale"]["fields"]

    flag, other, code = [["this", "flag"], False], [["==", ["this", "op"], 1], False], [["==", ["this", "op"], 2], True]
    assert port([flag, other, code]) == {"flag": 0, "op": 2}
    with pytest.raises(ValueError, match="cannot select"):
        port([[["==", ["last", "execute", "op"], 2], True]])
    with pytest.raises(ValueError, match="one value"):
        port([other])
    with pytest.raises(ValueError, match="ambiguous"):
        port([code], [code])
    with pytest.raises(ValueError, match="retire"):
        AlignedDMA.channel(
            {"WAIT": {}},
            load="IN",
            store="OUT",
            wait="WAIT",
            rule={"kind": "wait", "issues": ["IN"]},
            line_slice=(1, 2),
            row_bytes="8",
            beat_bytes="8",
            address_bits=32,
        )
