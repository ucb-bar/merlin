"""Which operators a design has in scope, which modules are chosen for it, and their sizes. The table has only what the
tests need."""

from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.computations import COMPUTATIONS
from merlin.testgen.modules.scope import Emitted, hand_offs, outside, scope, untested
from merlin.testgen.modules.sizes import around, tile_of
from merlin.testgen.modules.suite import choose, report
from merlin.testgen.workload.study_geometry import shape_probes

DESIGNS = Path(__file__).resolve().parents[2] / "examples/designs"
ONE, TWO = {"self": {"operand": 0}}, {"self": {"operand": 0}, "other": {"operand": 1}}
LINKS = {
    "add": [("add.Tensor", TWO), ("sub.Tensor", {**TWO, "alpha": {"literal": -1}})],
    "sub": [("sub.Tensor", TWO)],
    "mul": [("mul.Tensor", TWO), ("multiply.Tensor", TWO), ("neg.default", ONE, {"when": {"1": -1}})],
    "negf": [("neg.default", ONE)],
    "matmul": [("mm.default", TWO)],
    "exp": [("exp.default", ONE)],
    "div": [("div.Tensor", TWO)],
    "softmax": [("softmax.int", ONE)],
    "elu": [("elu.default", ONE)],
    "relu": [("elu.default", {**ONE, "alpha": {"literal": 0}})],
}
STEPS = {"add.Tensor": ["add"], "sub.Tensor": ["sub"], "addcmul.default": ["mul", "add"], "transpose.int": ["transpose"],
         "softmax.int": ["reduce_max", "sub", "exp", "reduce_sum", "div"], "elu.default": ["max"]}


@pytest.fixture(scope="module")
def table():
    computations, operators = {name: {"whole": []} for name in COMPUTATIONS}, {}
    for name, links in LINKS.items():
        for operator, arguments, *more in links:
            computations[name]["whole"].append({"op": f"aten.{operator}", "arguments": arguments, **(more[0] if more else {})})
            operators.setdefault(f"aten.{operator}", {"whole": [], "lowerings": []})["whole"].append(name)
    for operator, names in STEPS.items():
        operators.setdefault(f"aten.{operator}", {"whole": []})["lowerings"] = [
            [{"computation": name, "mlir": ""} for name in names]]
    return {"computations": computations, "operators": operators}


def limits(name, table):
    return scope(load_design(DESIGNS / name / "spec"), table)


def test_an_operator_is_in_scope_if_the_design_computes_it_or_all_of_its_steps(table):
    gemmini, mx = limits("gemmini", table), limits("mx_gemmini", table)
    assert {name.split(".")[1] for name in gemmini.operators} == {"add", "mul", "multiply", "neg", "mm", "addcmul"}
    assert mx.operators.keys() - gemmini.operators.keys() == {"aten.sub.Tensor", "aten.exp.default"}    # softmax has a div
    assert "negf" in gemmini.done and "negf" not in gemmini.computations


def test_an_operator_that_only_a_special_argument_turns_into_another_one_is_not_in_scope(table):
    """The table lowers elu with alpha = 0, which is a relu."""
    assert "max" in limits("gemmini", table).computations and "aten.elu.default" not in limits("gemmini", table).operators


def test_a_block_scaled_format_is_not_one_that_a_module_can_store(table):
    stored = [limits(name, table).small & {"i8", "f8E4M3FN"} for name in ("gemmini", "mx_gemmini", "atlas")]
    assert stored == [{"i8"}, set(), {"f8E4M3FN"}]


def module(operators, steps, small=()):
    return Emitted(frozenset(f"aten.{name}" for name in operators.split()), frozenset({*steps.split(), "copy"}),
                   tuple({"computation": name, "mlir": ""} for name in steps.split()), frozenset(small))


def test_an_operator_needs_no_test_if_all_its_steps_are_tested_movement_included():
    def way(names):
        return [{"computation": name, "mlir": ""} for name in names.split()]

    assert untested([way("broadcast mul"), way("mul copy")], {"mul"}) == set()
    assert untested([way("broadcast mul")], {"mul"}) == {"broadcast"}
    assert untested([[{"computation": None, "aten": "aten.sort.default"}]], {"mul"}) == {"?aten.sort.default"}


def test_hand_offs_follow_the_data_through_movement():
    def one(names, *sources):
        return [{"computation": name, "mlir": ""} for name in names.split()], set(sources)

    flow = [one("matmul", None), one("transpose", 0), one("exp mul", 1, None), one("log2", 2), one("exp", None)]
    assert hand_offs(flow, {"matmul", "exp", "mul"}) == {
        "array > vector": 1, "memory > array": 1, "memory > vector": 1, "vector > host": 1, "vector > vector": 1}


def test_modules_are_chosen_that_repeat_the_fewest_steps(table):
    mx = limits("mx_gemmini", table)
    found = {"swept": module("mm.default add.Tensor", "matmul transpose add"),
             "repeats": module("exp.default add.Tensor mul.Tensor", "add mul exp add"),
             "scale": module("mul.Tensor", "mul"),
             "activation": module("exp.default sub.Tensor", "exp sub"),
             "host": module("mul.Tensor softmax.int", "abs mul div"),
             "integer": module("sub.Tensor", "sub", ["i8"])}
    assert outside(found["host"].steps, mx.done) == ["div"]
    assert choose(found, mx, ["swept"]) == ["swept", "scale", "activation", "host"]        # abs needs the host here
    found["magnitude"] = module("abs.default", "abs")
    names = choose(found, mx, ["swept"])
    assert names == ["swept", "scale", "activation", "magnitude"]
    result = report(load_design(DESIGNS / "mx_gemmini/spec"), mx, found, names)
    assert result["modules"]["activation"]["only here"] == ["exp", "sub"]
    assert result["coverage"]["steps"] == {"in all modules": 6, "different": 6}
    assert result["missing"]["operators"]["aten.neg.default"]["steps that nothing tests"] == []
    assert result["missing"]["computations"]["quantize"] == ["mxfp4", "mxfp6_lut", "mxfp8"]


def test_sizes_follow_the_largest_tile_of_the_matrix_products():
    assert [tile_of(load_design(DESIGNS / name / "spec")) for name in ("gemmini", "mx_gemmini", "atlas")] == [16, 32, 32]


@pytest.mark.parametrize("tile", [16, 32])
def test_the_sweep_has_every_size_of_the_study_panel_and_no_shape_that_repeats_another(tile):
    shapes = [tuple(sizes.values()) for sizes in around(tile).values()]
    assert shapes[:3] == [(tile,) * 3, (1,) * 3, (tile - 1,) * 3]
    for axis in range(3):
        sizes = [shape[axis] for shape in shapes[3:]]
        assert len(set(sizes)) == len(sizes)
        assert {shape[axis] for shape, _ in shape_probes((tile,) * 3, (tile,) * 3)} == set(sizes)
    assert all(len(set(shape)) == 3 for shape in shapes[3:])
