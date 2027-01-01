"""A small independent array and negative examples for the physical DSL."""

from dataclasses import replace

import pytest

from merlin.contracts.architecture import VectorUnit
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
from merlin.contracts.isa.issue_rules import Wait
from merlin.contracts.isa.operands import InstructionCase, own
from merlin.contracts.isa.projections import BlockOutputs
from merlin.contracts.isa.rocc import Form, Instruction, SourceRegisters, word
from merlin.contracts.isa.traversal import Launch, Launches, ProductStages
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
    form = Form("setup", "Set bounds", SourceRegisters())
    controls = [Instruction(name, word(0x2B), i, [form], hw_ctrl=True) for i, name in enumerate(("GO", "RANGE"))]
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
    variants = InstructionCase([]), InstructionCase([])
    for case, flag in zip(variants, (False, True), strict=True):
        case.conditions = [(own.small, flag), (own.tile, False)]
        case.block = {"packing": 1 + flag, "tile": None, "row_step": 8}
    block = BlockOutputs(v.x, v.codes, v.scale, v.h, v.w, 8, 4, 64, variants, source_format="byte")
    args = {
        "memory": "ram",
        "group": v.group,
        "width": v.width,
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
    from merlin.contracts.isa.operands import Tile, own
    from merlin.contracts.isa.rv32 import (
        RV32I,
        InstructionCatalog,
        RegisterBankEncoding,
    )

    isa = InstructionCatalog()
    bank = RegisterBankEncoding("samples")
    form = RV32I.custom(0x0B, bank.write(8, 7, name="dst"), bank.read(10, 9, name="x"),
                        bank.read(12, 11, name="y"), function=(31, 28))
    dst, x, y = Tile("samples", own.dst), Tile("samples", own.x), Tile("samples", own.y)

    class Scale:
        A = dst.write(x * y)
        B = dst.write(x * y)

    from merlin.contracts.numerics.declarations import lane
    from merlin.contracts.numerics.dot import direct_lanes

    def arithmetic(rounding="nearest_even"):
        return direct_lanes({"scale": lane("multiply", rounding=rounding), "normalize": {}}, composites=("normalize",))

    math = arithmetic()
    operations = isa.equations(Scale, form.select(A=0, B=1), numerics=math)

    def bind(instructions, rules=math):
        return VectorUnit.lanes(isa, instructions, width=7, rows=2, arithmetic=rules, equations=()).mappings

    assert bind(operations[:1])["scale"]["instruction"] == {"id": "A"}
    assert "instruction" not in bind(operations[:1])["normalize"]
    with pytest.raises(ValueError, match="different catalog"):
        bind((replace(operations[0]),))
    with pytest.raises(ValueError, match="different arithmetic"):
        bind(operations[:1], arithmetic("truncate"))
    with pytest.raises(ValueError, match="distinct known composite"):
        direct_lanes({"scale": {}}, composites=("scale", "scale"))
    with pytest.raises(ValueError, match="ambiguous"):
        bind(operations)
    with pytest.raises(ValueError, match="retire"):
        AlignedDMA.channel(
            {"A": operations[0]},
            load="IN",
            store="OUT",
            rule=Wait(operations[0], ("IN",), "tag", {}),
            line_slice=(1, 2),
            row_bytes="8",
            beat_bytes="8",
            address_bits=32,
            max_bytes=64,
            capacity="4",
        )
