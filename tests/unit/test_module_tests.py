"""Which operators a design has in scope, what a program leaves to the host, which modules are chosen, and their sizes. The
table has only what the tests need."""

from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.computations import COMPUTATIONS
from merlin.testgen.modules.formats import formats_of
from merlin.testgen.modules.scope import Emitted, _folded, hand_offs, on_host, scope, untested
from merlin.testgen.modules.sizes import around, tile_of, usable
from merlin.testgen.modules.suite import report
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
    assert {name.split(".")[1] for name in gemmini.operators} == {"add", "mm"}
    assert {name.split(".")[1] for name in mx.operators.keys() - gemmini.operators.keys()} == {
        "sub", "mul", "multiply", "neg", "exp", "addcmul", "div", "softmax"}        # it divides with a reciprocal
    assert {"negf", "leaky_relu"} <= mx.done and "negf" not in mx.computations


def test_instructions_that_compilers_may_not_use_put_nothing_in_scope(table):
    """Only Gemmini's hardware loops compute convolutions, and the design forbids them."""
    assert not {name for name in limits("gemmini", table).computations if "conv" in name}
    assert "loop_matmul" in usable(load_design(DESIGNS / "mx_gemmini/spec")) and "loop_matmul" not in usable(
        load_design(DESIGNS / "gemmini/spec"))


def test_an_operator_that_only_a_special_argument_turns_into_another_one_is_not_in_scope(table):
    """The table lowers elu with alpha = 0, which is a relu."""
    assert "max" in limits("mx_gemmini", table).done and "aten.elu.default" not in limits("mx_gemmini", table).operators


def test_programs_use_the_formats_of_the_matrix_products():
    formats = [formats_of(load_design(DESIGNS / name / "spec")) for name in ("gemmini", "mx_gemmini", "atlas")]
    assert [(one.operand, one.vector) for one in formats] == [("i8", "i32"), ("f8E4M3FN", "bf16"), ("f8E4M3FN", "bf16")]


def one(names, *sources):
    """An operation of a program: its steps, and the numbers of the operations that it reads."""
    return tuple({"computation": name, "mlir": ""} for name in names.split()), set(sources)


def module(operators, steps, ends=("bf16",)):
    flow = one(steps, None),
    return Emitted(frozenset(f"aten.{name}" for name in operators.split()), frozenset({*steps.split(), "copy"}),
                   flow[0][0], frozenset(ends), flow)


def test_a_step_that_the_design_only_does_together_with_others_needs_all_of_them(table):
    """Gemmini scales a sum when it rounds it to int8, but multiplies no matrices element by element."""
    gemmini = limits("gemmini", table)
    assert on_host(module("", "matmul mul quantize", ["i8"]), gemmini) == []
    assert on_host(module("", "matmul max mul quantize", ["i8"]), gemmini) == []
    assert on_host(module("", "mul add quantize", ["i8"]), gemmini) == ["mul", "quantize"]


def test_a_program_in_other_formats_needs_the_host(table):
    mx = limits("mx_gemmini", table)
    assert on_host(module("", "matmul exp", ["f8E4M3FN", "bf16"]), mx) == []
    assert on_host(module("", "exp", ["bf16", "f32"]), mx) == ["a tensor of f32"]


def test_to_widen_the_factors_belongs_to_the_product():
    flow = [one("dequantize", None), one("transpose", 0), one("matmul", 1, None), one("dequantize", None), one("exp", 3),
            one("quantize dequantize", 4), one("matmul", 5)]
    assert [[step["computation"] for step in own] for own, _ in _folded(flow)] == [
        [], ["transpose"], ["matmul"], ["dequantize"], ["exp"], ["quantize"], ["matmul"]]


def test_an_operator_needs_no_test_if_all_its_steps_are_tested_movement_included():
    def way(names):
        return [{"computation": name, "mlir": ""} for name in names.split()]

    assert untested([way("broadcast mul"), way("mul copy")], {"mul"}) == set()
    assert untested([way("broadcast mul")], {"mul"}) == {"broadcast"}
    assert untested([[{"computation": None, "aten": "aten.sort.default"}]], {"mul"}) == {"?aten.sort.default"}


def test_hand_offs_follow_the_data_through_movement():
    flow = [one("matmul", None), one("transpose", 0), one("exp mul", 1, None), one("log2", 2), one("exp", None)]
    assert hand_offs(flow, {"matmul", "exp", "mul"}) == {
        "array > vector": 1, "memory > array": 1, "memory > vector": 1, "vector > host": 1, "vector > vector": 1}


def test_the_report_says_what_only_one_module_tests_and_what_is_left_to_the_host(table):
    mx = limits("mx_gemmini", table)
    found = {"swept": module("mm.default add.Tensor", "matmul transpose add"),
             "activation": module("exp.default sub.Tensor", "exp sub"),
             "split": module("mul.Tensor elu.default", "mul elu")}
    result = report(load_design(DESIGNS / "mx_gemmini/spec"), mx, found, list(found))
    assert result["modules"]["split"]["on the host"] == ["elu"]
    assert result["coverage"]["modules"] == {"on the device alone": 2, "in all": 3}
    assert result["modules"]["activation"]["only here"] == ["exp", "sub"]
    assert result["coverage"]["steps"] == {"in all modules": 6, "different": 6}
    assert result["missing"]["operators"]["aten.neg.default"]["steps that nothing tests"] == []
    assert result["missing"]["computations"]["rsqrt"] == ["bf16"]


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
