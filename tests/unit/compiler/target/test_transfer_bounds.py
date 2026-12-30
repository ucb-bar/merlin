"""Every transfer-emitting pass bounds its rows by the design's DMA fact.

An earlier FireSim run hung on 112-byte int8 move-in rows; Gemmini's DMA
moves at most 64 bytes per row. Each emitter must refuse (or split) that row.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from tests.assertions import raises
from hardware_fixture import dma_bounds, dma_mover, synthetic
from test_dense_row_join import case, schedule

from merlin.compiler.schedule.commands.ir import Call, Const, CommandSchedule, Loop, Var
from merlin.compiler.target.common.pipeline.storage_contracts import StorageWindow
from merlin.compiler.target.common.transfers import TransferBounds, TransferBoundsError, resolve_transfer_bounds
from merlin.compiler.target.systolic.convolution.tile_transfers import (
    ConvolutionOutputTile,
    ConvolutionReadoutTransferLaw,
    plan_convolution_readout_transfers,
)
from merlin.compiler.target.systolic.convolution.windows import CountedConvolutionPlan, Window2D
from merlin.compiler.target.systolic.panels.load_coalescing import (
    TileLoadAddressLaw,
    TileLoadCoalescing,
    TileLoadLaw,
    TileLoadMapping,
    TileStoreAddressLaw,
    expand_tile_load_mapping,
)
from merlin.compiler.target.systolic.panels.tile_loads import expand_panel_tile_loads
from merlin.compiler.target.systolic.panels.transfers import (
    AffineMatrixSource,
    PackedPanelLayout,
    PanelTransfer,
    check_panel_transfers,
    plan_packed_panels,
    resolve_panel_transfer_limits,
)
from merlin.contracts.hardware import facts as hardware_facts
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
ROW = "112 B exceeds the dma load bound of 64 B"


def dma(design, direction="load"):
    return resolve_transfer_bounds(hardware_facts.load(DESIGNS / design / "spec"), "dma", direction)


GEMMINI, GEMMINI_STORE = dma("gemmini"), dma("gemmini", "store")


@pytest.mark.parametrize(
    "design,limit,alignment",
    [("gemmini", 64, 1), ("mx_gemmini", 64, 1), ("atlas", 4096, 32)],
)
@pytest.mark.parametrize("direction", ["load", "store"])
def test_each_design_states_its_dma_bound_as_a_spec_fact(design, limit, alignment, direction):
    facts = hardware_facts.load(DESIGNS / design / "spec")
    assert dma(design, direction) == TransferBounds("dma", direction, limit, alignment, alignment)
    for field in ("max_row_bytes", "size_multiple", "address_multiple"):
        source = facts.source(("facts", "transfers", "dma", direction, field))
        assert source.spec == f"sw.transfers.dma.{direction}.{field}"


def test_a_design_must_state_its_transfers_and_an_absent_mover_is_refused():
    design = load_design(DESIGNS / "gemmini" / "spec")
    software = {key: value for key, value in design.software.items() if key != "transfers"}
    with raises(ValueError, contains="invalid view fields"):
        replace(design, software=software)
    for mover, reason in ((dma_mover(63, size_multiple=2), "size units"), ({"load": dma_mover(64)["load"]}, "load and store")):
        with raises(ValueError, contains=reason):
            replace(design, software={**design.software, "transfers": {"dma": mover}})
    with raises(ValueError, contains="unresolved fact path"):
        resolve_transfer_bounds(hardware_facts.load(DESIGNS / "gemmini" / "spec"), "scatter", "load")


def test_checker_refuses_the_wide_row_and_admits_a_64_byte_row():
    with raises(TransferBoundsError, contains="move-in row of 112 B exceeds the dma load bound of 64 B per row"):
        GEMMINI.check_row(112, what="move-in row")
    assert GEMMINI.check_row(64) == 64
    assert GEMMINI.max_columns(1, 16) == 64 and GEMMINI.max_columns(4, 16) == 16


def test_atlas_checker_follows_its_transfer_size_and_beat_alignment():
    atlas = dma("atlas")
    assert atlas.check_row(4096, address=0x8000_0020) == 4096
    with raises(TransferBoundsError, contains="4128 B exceeds the dma load bound of 4096 B"):
        atlas.check_row(4128)
    with raises(TransferBoundsError, contains="not a multiple of the dma load size unit of 32 B"):
        atlas.check_row(112)
    with raises(TransferBoundsError, contains="not aligned to 32 B"):
        atlas.check_row(64, address=0x8000_0010)
    assert atlas.max_columns(1, 16) == 4096 and atlas.max_columns(2, 3) == 2016


def test_load_coalescing_refuses_112_byte_rows_and_splits_at_64():
    with raises(TransferBoundsError, contains=ROW):
        TileLoadCoalescing(16, 224, 16, 112, 0, 16, 16384, 1, GEMMINI)
    law = TileLoadCoalescing(16, 224, 16, 64, 0, 16, 16384, 1, GEMMINI)
    assert [width for _, width, _ in law.commands()] == [64, 64, 64, 32]
    with raises(TransferBoundsError, contains="128 B exceeds"):
        TileLoadCoalescing(16, 64, 16, 32, 0, 16, 16384, 4, GEMMINI)


@pytest.mark.parametrize("law_type", [TileLoadAddressLaw, TileLoadLaw])
def test_tile_load_laws_refuse_112_byte_rows_by_name(law_type):
    with raises(TransferBoundsError, contains="tile load row of 112 columns of " + ROW):
        law_type(16, 16, 112, 1, 224, 16, "wide-row-replay", GEMMINI)
    assert law_type(16, 16, 64, 1, 224, 16, "wide-row-fixed", GEMMINI).max_columns == 64


def test_tile_store_law_refuses_112_byte_rows():
    with raises(TransferBoundsError, contains=ROW.replace("load", "store")):
        TileStoreAddressLaw(16, 16, 112, 1, 224, 16, "scaled-readout", "wide-row-store", GEMMINI_STORE)
    with raises(ValueError, contains="tile store addressing"):
        TileStoreAddressLaw(16, 16, 64, 1, 224, 16, "scaled-readout", "load-bounds", GEMMINI)


def _wide_load(columns):
    law = TileLoadAddressLaw(16, 16, 64, 1, 224, 16, "wide-row-tile-loads", GEMMINI)
    # A law whose column choice drifted past the fact after construction.
    object.__setattr__(law, "max_columns", columns)
    call = Call("load", (("src", Var("i") * 16), ("dst", Var("i") * 16), ("rows", Const(16)), ("cols", Const(columns))))

    def project(call):
        a = dict(call.args)
        return TileLoadMapping("source", "local", a["src"], a["dst"], a["rows"], a["cols"], law)

    return CommandSchedule("wide-row", (), (Loop("i", 2, (call,)),)), project


def test_tile_loads_check_every_actual_wide_row():
    kernel, project = _wide_load(112)
    mapping = project(kernel.body[0].body[0])
    with raises(TransferBoundsError, contains="actual row of 112 columns of " + ROW):
        expand_tile_load_mapping(mapping)
    with raises(TransferBoundsError, contains=ROW):
        expand_panel_tile_loads(kernel, project=project, encode_band=lambda call, band: call)
    kernel, project = _wide_load(64)
    assert len(expand_tile_load_mapping(project(kernel.body[0].body[0]))) == 4


def _panel_declaration(limit):
    keys = ("max_rows", "max_row_bytes", "address_alignment", "row_bytes_multiple", "max_source_stride_bytes",
            "max_destination_stride_bytes")
    paths = {"max_row_bytes": limit, "address_alignment": ("transfers", "dma", "load", "address_multiple"),
             "row_bytes_multiple": ("transfers", "dma", "load", "size_multiple")}
    return {
        "schema": "merlin.panel_transfer_limits",
        "mover": "dma",
        "limits": {key: {"fact": ["facts", *paths.get(key, ("memories", "scratchpad", "bytes"))]} for key in keys},
        "semantics": {"copy": "exact_bytes", "completion": "synchronous", "zero_fill": "exact_zero_bytes"},
    }


def test_panel_transfers_split_112_byte_rows_and_refuse_a_wider_selected_bound():
    facts = hardware_facts.load(DESIGNS / "gemmini" / "spec").document
    with raises(TransferBoundsError, contains="262144 B exceeds the dma load bound of 64 B"):
        resolve_panel_transfer_limits(_panel_declaration(("memories", "scratchpad", "bytes")), facts)
    limits = resolve_panel_transfer_limits(_panel_declaration(("transfers", "dma", "load", "max_row_bytes")), facts)
    assert limits.max_row_bytes == 64 and limits.transfer == GEMMINI
    source = AffineMatrixSource("external", (4, 112), 1, 0, 112, 1, 0, 448)
    layout = PackedPanelLayout((4, 112), 1, (4, 16), (1, 7), 1,
                               StorageWindow("operand", "private", 0, 4096, 16, 4096, "invocation_private"))
    plan = plan_packed_panels(source, layout, limits)
    assert max(operation.row_bytes for operation in plan.transfers) == 64
    wide = (PanelTransfer(0, 0, 4, 112, 112, 112),)
    with raises(TransferBoundsError, contains="actual panel transfer row of " + ROW):
        check_panel_transfers(source, layout, limits, wide)


def _readout(max_columns, transfer=GEMMINI_STORE):
    plan = CountedConvolutionPlan(Window2D((1, 4, 4, 16), (1, 1)), 128, 16, 4, 16, 16, 64, 128, 0, 16, 0)
    law = ConvolutionReadoutTransferLaw("hardware", "numerics", plan.identity, "qualification", 16, 16, max_columns,
                                        ((0, 128, "a" * 64),), transfer, True, True, True)
    tiles = tuple(ConvolutionOutputTile(16 * b, 16, 16 * b) for b in range(8))
    return plan_convolution_readout_transfers(plan, tiles, law, rows=4)


def test_convolution_readout_refuses_112_byte_rows_and_groups_at_64():
    with raises(TransferBoundsError, contains="wide readout row of 112 int8 columns of " + ROW.replace("load", "store")):
        _readout(112)
    assert [sum(tile.columns for tile in group) for group in _readout(64)] == [64, 64]


def test_row_join_checks_every_emitted_row():
    args = case()
    assert schedule(args).report["host_tensor_copy_bytes"] == 0
    # The joined output rows move 16 int32 columns: 64 B, past a 32-byte mover.
    narrow = replace(args[-1], store=dma_bounds(32, "store"))
    with raises(TransferBoundsError, contains="row join transfer row of 16 columns of 64 B exceeds"):
        schedule((*args[:-1], narrow))


def test_synthetic_facts_without_a_mover_supply_no_bound():
    facts = synthetic({"target": "neutral", "memories": {"local": {"bytes": 64}}})
    with raises(ValueError, contains="unresolved fact path"):
        resolve_transfer_bounds(facts, "dma", "load")
