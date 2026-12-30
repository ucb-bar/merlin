import os
import time
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects.builtin import ModuleOp, TensorType, i8, i32
from xdsl.dialects.func import FuncOp
from xdsl.ir import Region

from merlin.compiler.interface.regions import RegionRefused, decode, matches
from merlin.contracts import load_design
from merlin.testgen.support.region_rows import _sum_wraps, region_obligations
from merlin.testgen.support.search import isolated
from merlin.verification.design_reference import region

GEMMINI = load_design("examples/designs/gemmini/spec")


def linear(rows, terms, constant):
    row, operand, column, weight = map(np.array, zip(*terms, strict=True))
    return SimpleNamespace(rows=rows, row=row, operand=operand, column=column, weight=weight, constant=np.array(constant))


def test_the_reference_sums_scales_and_saturates_each_output():
    terms = [(0, 0, 0, 1), (0, 0, 1, 1), (1, 1, 0, -2)]
    inputs = [np.array([3, 4], np.int8), np.array([100], np.int8)]
    raw = SimpleNamespace(linear=linear(2, terms, [0, 5]), result=TensorType(i32, [2]), exit="raw", scale=None, relu=False)
    scaled = SimpleNamespace(linear=linear(2, terms, [0, 5]), result=TensorType(i8, [2]), exit="scaled",
                             scale=np.array([0.5, 1.0], np.float32), relu=False)
    first, second = region(GEMMINI, [raw, scaled], inputs)
    np.testing.assert_array_equal(first, np.array([7, -195], np.int32), strict=True)
    np.testing.assert_array_equal(second, np.array([4, -128], np.int8), strict=True)


def test_the_reference_moves_words_without_arithmetic():
    moved = SimpleNamespace(linear=linear(3, [(0, 0, 1, 1), (2, 0, 0, 1)], [0, 9, 0]), result=TensorType(i8, [3]),
                            exit="copy", scale=None, relu=False)
    np.testing.assert_array_equal(region(GEMMINI, [moved], [np.array([1, -2], np.int8)])[0],
                                  np.array([-2, 9, 1], np.int8), strict=True)


def forms(design, name):
    return {(o.form, o.exit, o.geometry): o.expect_match for o in region_obligations(design, name)}


def test_every_declared_bound_has_a_legal_and_an_illegal_program():
    weighted = forms(GEMMINI, "weighted")
    assert {exit for _, exit, _ in weighted} == {"raw", "scaled"}
    assert {"tile", "tail"} <= {geometry for *_, geometry in weighted}
    assert weighted["weight.least.i8", "raw", "tail"] and not weighted["weight.below.i8", "raw", "tail"]
    assert weighted["weight.greatest.i8", "raw", "tail"] and not weighted["weight.above.i8", "raw", "tail"]
    assert not weighted["input.i32", "raw", "tail"]
    wide = forms(GEMMINI, "weighted_wide")
    assert {exit for _, exit, _ in wide} == {"raw", "wrapped", "rectified"}
    assert wide["weight.least.i32", "raw", "tail"] and wide["weight.greatest.i8", "raw", "tail"]
    assert not any(side in form for form, *_ in wide for side in ("weight.below", "weight.above"))
    assert wide["weight.far.i32", "raw", "tail"] and not any("far" in form for form, *_ in weighted)
    transfer = forms(GEMMINI, "transfer")
    assert transfer["constant", "copy", "tile"] and not transfer["terms.above", "copy", "tail"]


@pytest.mark.parametrize("name", GEMMINI.software["region_mappings"])
def test_the_decoder_agrees_with_every_program_of_a_row(name):
    for item in region_obligations(GEMMINI, name):
        types = list(item.block.arg_types)
        try:
            decoded = decode(GEMMINI, item.block)
        except RegionRefused:
            assert not item.expect_match, item
            continue
        assert (decoded[0].exit == item.exit and name in matches(GEMMINI, decoded, types)) == item.expect_match, item


def test_only_a_program_that_no_mapping_admits_is_left_to_the_host():
    pytest.importorskip("torch")
    from merlin.testgen.support.generate import _left_to_host

    design = deepcopy(GEMMINI)
    design.software["region_mappings"]["weighted_wide"]["weights"] = [-128, 127]

    def module(block):
        signature = list(block.arg_types), [value.type for value in block.last_op.operands]
        return ModuleOp([FuncOp("forward", signature, Region(block))])

    left = {(name, o.form) for name in design.software["region_mappings"] for o in region_obligations(design, name)
            if _left_to_host(design, module(o.block))}
    assert left == {("weighted", "weight.below.i8"), ("weighted", "weight.above.i8"), ("weighted_wide", "weight.far.i32"),
                    *(("weighted_wide", f"weight.{side}.i{bits}") for side in ("below", "above") for bits in (8, 32))}


def test_a_tighter_row_moves_its_own_illegal_programs():
    design = deepcopy(GEMMINI)
    design.software["region_mappings"]["weighted"]["terms"] = 5
    bounded = {o.form: o for o in region_obligations(design, "weighted")}
    assert bounded["terms.greatest"].expect_match and not bounded["terms.above"].expect_match
    assert bounded["terms.greatest"].block.args[0].type.get_shape() == (5,)
    assert bounded["terms.above"].block.args[0].type.get_shape() == (6,)


def test_a_sum_past_the_format_is_legal_only_where_the_design_wraps():
    assert _sum_wraps(GEMMINI, "accumulator")
    design = deepcopy(GEMMINI)
    design.numerics["reductions"]["raw_i8"]["add"] = None
    assert not _sum_wraps(design, "accumulator")


def run_or_fail(item):
    if item == "crash":
        os._exit(3)
    if item == "stall":
        time.sleep(60)
    if isinstance(item, Path):
        with item.open("a") as stream:
            while True:
                print("still here", file=stream, flush=True)
                time.sleep(.01)
    if isinstance(item, tuple):
        while not item[0].exists():
            time.sleep(.01)
        raise ValueError("the real error")
    return item.upper()


def test_a_crash_or_a_stall_costs_only_its_own_item():
    pytest.importorskip("torch")
    items = ["a", "crash", "b", "stall", "c"]
    assert isolated(run_or_fail, items, 2, timeout=6) == ["A", "worker_lost", "B", "worker_lost", "C"]


def test_an_error_in_the_search_itself_is_raised():
    pytest.importorskip("torch")
    with pytest.raises(RuntimeError, match="AttributeError"):
        isolated(run_or_fail, [1], 1)


def test_no_worker_still_writes_files_after_an_error(tmp_path):
    pytest.importorskip("torch")
    log = tmp_path / "log"
    with pytest.raises(RuntimeError, match="the real error"):
        isolated(run_or_fail, [log, (log,)], 2)
    size = log.stat().st_size
    time.sleep(.2)
    assert log.stat().st_size == size
