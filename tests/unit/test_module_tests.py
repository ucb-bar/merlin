"""Which operators a design has in scope, which modules are chosen for it, and their sizes. The table has only what the
tests need."""

from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.computations import COMPUTATIONS
from merlin.testgen.modules.scope import Emitted, outside, scope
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
    assert {name.split(".")[1]: kind for name, (kind, _) in gemmini.operators.items()} == {
        "add": "one", "mul": "one", "multiply": "one", "neg": "one", "mm": "one", "addcmul": "several"}
    assert mx.operators.keys() - gemmini.operators.keys() == {"aten.sub.Tensor", "aten.exp.default"}    # softmax has a div
    assert gemmini.operators["aten.mul.Tensor"] == gemmini.operators["aten.multiply.Tensor"]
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


def test_the_fewest_modules_are_chosen_and_the_host_only_for_what_nothing_else_tests(table):
    mx = limits("mx_gemmini", table)
    found = {"small": module("add.Tensor", "add"),
             "large": module("add.Tensor mm.default", "matmul add transpose"),
             "host": module("mul.Tensor multiply.Tensor softmax.int", "mul div"),
             "integer": module("exp.default", "exp", ["i8"])}
    assert choose(found, mx) == ["large", "host"]
    found["other"] = module("mul.Tensor", "mul")
    assert choose(found, mx) == ["large", "other"]
    assert outside(found["host"].steps, mx.done) == ["div"]
    result = report(load_design(DESIGNS / "mx_gemmini/spec"), mx, found, ["large", "other"])
    assert result["same as a tested operator"] == ["aten.multiply.Tensor"]
    assert result["missing"]["operators"]["aten.exp.default"] == ["integer"]
    assert result["missing"]["computations"]["quantize"] == ["mxfp4", "mxfp6_lut", "mxfp8"]


def test_sizes_follow_the_largest_tile_of_the_matrix_products():
    assert [tile_of(load_design(DESIGNS / name / "spec")) for name in ("gemmini", "mx_gemmini", "atlas")] == [16, 32, 32]


def test_the_sweep_has_the_shapes_of_the_study_panel_under_readable_names():
    found = {name: tuple(sizes.values()) for name, sizes in around(16).items()}
    assert {shape for shape, _ in shape_probes((16, 16, 16), (16, 16, 16))} == set(found.values()) - {(17, 17, 17)}
    assert (found["mkn16"], found["m1"], found["k33"], found["mn15"], found["mkn17"]) == (
        (16, 16, 16), (1, 16, 16), (16, 33, 16), (15, 16, 15), (17, 17, 17))
