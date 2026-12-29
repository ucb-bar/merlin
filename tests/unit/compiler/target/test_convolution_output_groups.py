# Migrated from merlin-full-model@e7df771e8: merlin/tests/infra/test_convolution_output_groups.py
"""Every live M/N tile has a private row window until complete readout."""

from dataclasses import replace

import numpy as np
import pytest

from tests.assertions import raises

from merlin.compiler.target.systolic.convolution.input_rows import plan_convolution_resident_panel
from merlin.compiler.schedule.blocks import Geometry
from merlin.compiler.target.systolic.convolution.output_groups import plan_convolution_output_group


@pytest.mark.parametrize("ci,co,pixels,expected", [(64, 64, 12544, 16), (128, 128, 3136, 8),
                                                (256, 256, 784, 9), (17, 19, 30, 2)])
def test_every_spatial_and_column_tail_retains_distinct_bounded_live_rows(ci, co, pixels, expected):
    geometry = Geometry(16, 16384, 4096, 1024, True, {})
    panel = plan_convolution_resident_panel((3, 3, ci, co), geometry, private_rows_owned=True)
    group = plan_convolution_output_group(panel, pixels)
    assert group.row_blocks == expected
    lhs = [group.lhs_row(row) for row in range(group.row_blocks)]
    assert len(set(lhs)) == group.row_blocks
    assert max(lhs) + panel.tile <= panel.rhs_base
    for active in range(1, panel.column_blocks + 1):
        accumulators = [group.accumulator_row(row, column, active_column_blocks=active)
                        for row in range(group.row_blocks) for column in range(active)]
        assert len(set(accumulators)) == group.row_blocks * active
        assert max(accumulators) + panel.tile <= panel.accumulator_capacity_rows
    assert plan_convolution_output_group(panel, pixels, max_row_blocks=1).row_blocks == 1
    for changes in ({"row_blocks": 0}, {"row_blocks": True},
                    {"row_blocks": panel.accumulator_capacity_rows // panel.accumulator_rows + 1}):
        with raises(ValueError, contains="live spatial/output group"):
            replace(group, **changes)
    with raises(ValueError, contains="spatial tile"):
        group.lhs_row(group.row_blocks)
    with raises(ValueError, contains="column tile"):
        group.accumulator_row(0, panel.column_blocks)


@pytest.mark.parametrize("pixels,maximum", [(0, 4), (1, 0), (True, 4), (1 << 63, 4), (17, True)])
def test_unknown_or_overflowing_extent_and_expansion_bound_refuse(pixels, maximum):
    panel = plan_convolution_resident_panel((1, 1, 16, 16), Geometry(16, 128, 64, 64, True, {}),
                                             private_rows_owned=True)
    with raises(ValueError, contains="bounded spatial"):
        plan_convolution_output_group(panel, pixels, max_row_blocks=maximum)


# Fig. 11 layouts: 3x3 SAME int8 convolutions (batch, height, CI, CO), height == width.
FIG11 = [(4, 28, 128, 128), (2, 28, 128, 128), (4, 29, 128, 128), (4, 28, 128, 129)]


def rolling(shape, cout, *, primitive=4, operand_rows=1024, accumulator_rows=128, max_output_rows=1, bias=False):
    """An issued rolling schedule, its full-K RHS residency and ring input rows."""
    from test_convolution_column_retention import law as retention_law
    from test_convolution_load_issue import law as issue_law

    from merlin.compiler.target.systolic.convolution.choices import (
        ConvolutionExplorationSource,
        ConvolutionRhsResidencyLaw,
        ConvolutionScheduleChoice,
        plan_convolution_rhs_residency,
        plan_convolution_schedule,
    )
    from merlin.compiler.target.systolic.convolution.tile_transfers import (
        ConvolutionComputeEpochLaw,
        ConvolutionReadoutEpochLaw,
    )
    from merlin.compiler.target.systolic.convolution.windows import ConvolutionResidentInputRows, CountedConvolutionPlan, Window2D
    from merlin.compiler.target.systolic.panels.array_retention import DenseArrayRetentionAdmission

    window = Window2D(shape, (3, 3), padding=(1, 1, 1, 1))
    ow = window.output_spatial[1]
    pitch = (shape[2] + 2 + primitive - 1) // primitive * primitive
    slots = 3 + max_output_rows - 1
    ring = slots * pitch * ((shape[3] + primitive - 1) // primitive)
    plan = CountedConvolutionPlan(window, cout, primitive, min(primitive, ow), primitive, primitive, operand_rows,
                                  accumulator_rows, 0, ring, 0, bias)
    intervals = tuple((n, min(primitive, cout - n)) for n in range(0, cout, primitive))
    source = ConvolutionExplorationSource(plan, intervals, "independent-original-source")
    pairs = 9 * ((shape[3] + primitive - 1) // primitive) * len(intervals) * 16
    retention = replace(retention_law(), max_live_tiles=len(intervals), independent_output_rows=True,
                        no_intermediate_observers=True)
    scope = dict(hardware_identity="neutral", numerical_policy_identity="source-i32")
    epoch = ConvolutionComputeEpochLaw("neutral", "source-i32", "original-selected-queue",
        "separately-checked-cross-queue-dependencies", pairs,
        local_read_after_write=True, local_write_after_read=True, local_write_after_write=True,
        accumulator_result_visibility=True, operand_consumption_retirement=True,
        ordered_configuration_capture=True, adjacent_descriptor_compute=True,
        finite_queue_pair_progress=True, complete_device_drain=True, exclusive_private_state=True)
    schedule = plan_convolution_schedule(source, ConvolutionScheduleChoice(None, True, pairs), retention_law=retention,
                                         issue_law=replace(issue_law(), load_issue_budget=1 << 20, **scope),
                                         epoch_law=epoch)
    rhs_law = ConvolutionRhsResidencyLaw("neutral", "source-i32", "original-immutable-weights",
        "separate-source-bound-transfer-and-preservation", weight_transfer_only=True,
        immutable_mapped_disjoint_buffers=True, other_effects_preserve_rhs=True,
        exclusive_private_rows=True, entry_quiescence_and_complete_preparation=True)
    rhs = plan_convolution_rhs_residency(schedule, operand_rows=operand_rows, law=rhs_law)
    rows = ConvolutionResidentInputRows(window, source.identity, primitive, 0, pitch, slots, 0, ring, primitive,
                                        halo_value=0)
    readout = ConvolutionReadoutEpochLaw("neutral", "source-i32", "original-store-source",
        "conditional-source-check", 1 << 10, 2, local_read_after_write=True,
        accumulator_result_visibility=True, ordered_configuration_capture=True,
        finite_queue_progress=True, complete_device_drain=True, exclusive_private_state=True)
    array = DenseArrayRetentionAdmission("neutral", "source-i32", "TEST-ONLY-original-fresh-stay")
    return schedule, rhs, rows, readout, array


@pytest.mark.parametrize("batch,height,ci,co", FIG11)
@pytest.mark.parametrize("output_rows", [1, 4])
def test_group_planner_declines_when_live_columns_exceed_free_accumulator_rows(batch, height, ci, co, output_rows):
    from merlin.compiler.target.systolic.convolution.output_groups import (
        plan_rolling_convolution_output_group,
        plan_rolling_convolution_row_fragments,
    )

    shape = (batch, height, height, ci)
    columns = (co + 15) // 16 * 16
    # A 16x16 array with 16K operand rows; the accumulator holds all live columns or one block fewer.
    for accumulator_rows, fits in ((1024, True), (columns - 16, False)):
        schedule, rhs, rows, _, _ = rolling(shape, co, primitive=16, operand_rows=16384,
                                            accumulator_rows=accumulator_rows, max_output_rows=output_rows)
        group = plan_rolling_convolution_output_group(schedule, rhs, rows, max_output_rows=output_rows)
        if fits:
            assert group is not None and group.panel.accumulator_rows == columns
            assert group.row_blocks * group.panel.accumulator_rows <= group.panel.accumulator_capacity_rows
        else:
            assert group is None
            assert plan_rolling_convolution_row_fragments(schedule, rhs, rows, max_output_rows=output_rows) is None


def emit(schedule, rhs, rows, readout, group, array):
    """Execute the emitted effects on a small model; return outputs, fresh flags and the receipt."""
    from test_counted_convolution import Integers

    from merlin.compiler.target.systolic.convolution.exploration import emit_convolution_schedule

    p = schedule.source.plan
    shape, co, tile = p.window.input_shape, p.output_channels, p.primitive
    ci = shape[-1]
    image = (np.arange(np.prod(shape)) % 7 - 3).reshape(shape).astype(np.int8)
    weights = (np.arange(9 * ci * co) % 5 - 2).reshape(9 * ci, co).astype(np.int8)
    sp, acc, loaded, written, fresh = {}, {}, {}, {}, []
    retained = None

    def lower(kind, a):
        nonlocal retained
        if kind in ("stage_input_rows", "fill_input_rows"):
            for r in range(a["rows"]):
                for c in range(a["columns"]):
                    sp[a["local_row"] + (c // tile) * a["block_stride_rows"] + r, c % tile] = (
                        a["value"] if kind == "fill_input_rows"
                        else int(image.ravel()[a["first_element"] + r * a["row_stride_elements"] + c]))
        elif kind == "load_weight":
            for r in range(a["rows"]):
                for c in range(a["columns"]):
                    sp[a["local_row"] + r, c] = int(weights[a["reduction_row"] + r, a["output_column"] + c])
            loaded[a["local_row"]] = a["reduction_row"], a["output_column"]
        elif kind == "compute":
            identity = loaded[a["rhs_row"]], a["depth"], a["columns"]
            # A stay must find the array still holding the RHS of this product.
            assert a.get("fresh_weights", True) or retained == identity
            retained = identity
            fresh.append(a.get("fresh_weights", True))
            lhs = np.array([[sp[a["lhs_row"] + r, c] for c in range(a["depth"])] for r in range(a["rows"])])
            rhs_tile = np.array([[sp[a["rhs_row"] + r, c] for c in range(a["columns"])] for r in range(a["depth"])])
            value = lhs.astype(np.int64) @ rhs_tile.astype(np.int64)
            for r in range(a["rows"]):
                for c in range(a["columns"]):
                    key = a["accumulator_row"] + r, c
                    acc[key] = value[r, c] if a["first_reduction"] else acc[key] + value[r, c]
        elif kind == "store":
            for r in range(a["rows"]):
                for c in range(a["columns"]):
                    written[a["output_row"] + r, a["output_column"] + c] = acc[
                        a["accumulator_row"] + (c // p.column_tile) * tile + r, c % p.column_tile]
        else:
            raise AssertionError(kind)

    report = emit_convolution_schedule(schedule, Integers(), lower, complete=lambda *_: None, rhs=rhs,
                                       input_rows=rows, readout_law=readout, output_group=group, array_law=array)
    oh, ow = p.window.output_spatial
    padded = np.pad(image, ((0, 0), (1, 1), (1, 1), (0, 0))).astype(np.int64)
    expected = sum(padded[:, y : y + oh, x : x + ow] @ weights.reshape(3, 3, ci, co)[y, x].astype(np.int64)
                   for y in range(3) for x in range(3))
    actual = np.array([written[r, c] for r in range(shape[0] * oh * ow) for c in range(co)])
    assert np.array_equal(actual.reshape(expected.shape), expected)
    return fresh, report


@pytest.mark.parametrize("shape,co", [((1, 5, 5, 5), 9), ((2, 6, 6, 4), 5)])
def test_grouped_outputs_without_array_law_reload_weights_for_every_consumer(shape, co):
    from merlin.compiler.target.systolic.convolution.output_groups import plan_rolling_convolution_output_group

    schedule, rhs, rows, readout, array = rolling(shape, co)
    group = plan_rolling_convolution_output_group(schedule, rhs, rows)
    assert group is not None and group.row_blocks > 1
    ungrouped, _ = emit(schedule, rhs, rows, readout, None, None)
    retained, _ = emit(schedule, rhs, rows, readout, group, array)
    reloaded, report = emit(schedule, rhs, rows, readout, group, None)
    assert len(reloaded) == len(retained) == len(ungrouped)
    assert all(reloaded) and not all(retained)
    assert report["spatial_output_group"]["array_law_sha256"] is None
    with raises(ValueError, contains="different original contract"):
        emit(schedule, rhs, rows, readout, group, replace(array, hardware_identity="other"))
