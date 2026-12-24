"""The ATen operators of a computation are found by what they compute, and the parts of an operator by lowering it."""

import pytest

pytest.importorskip("torch")

from merlin.testgen.support.aten import aten_table  # noqa: E402


@pytest.fixture(scope="module")
def table():
    names = {"add.Tensor", "relu.default", "clamp.default", "ge.Scalar", "fmax.default", "mm.default", "linear.default",
             "conv2d.default", "max.dim", "batch_norm.default", "layer_norm.default", "sum.dim_IntList",
             "new_empty.default", "unique_consecutive.default", "slow_conv3d.default", "mode.default", "transpose.int",
             "narrow.default", "quantile.scalar", "squeeze.default", "clone.default"}
    return aten_table({f"aten.{name}" for name in names}, processes=2)


def links(table, computation, **condition):
    return {entry["op"].removeprefix("aten."): entry["arguments"] for entry in table[0][computation]
            if all(entry.get(key) == value for key, value in condition.items())}


def test_arguments_operands_axes_and_sizes_are_bound(table):
    assert links(table, "matmul", operands=2)["mm.default"] == {"self": {"operand": 0}, "mat2": {"operand": 1}}
    assert links(table, "matmul")["linear.default"]["weight"] == {"operand": 1, "axes": "nk"}
    assert links(table, "reduce_max", result=None)["max.dim"]["dim"] == {"attribute": "axes", "single": True}
    assert links(table, "argmax", result=1).keys() == {"max.dim"}
    assert links(table, "layer_norm")["layer_norm.default"]["normalized_shape"] == {"size": ["c"]}
    depthwise = links(table, "depthwise_conv_2d_nhwc_hwc", result_axes="ncHW")["conv2d.default"]
    assert (depthwise["weight"]["axes"], depthwise["groups"]) == ("c1hw", {"size": "c"})


def test_a_constant_operand_links_the_operator_made_for_it(table):
    assert links(table, "max", when={0: 0}).keys() == {"relu.default"}
    assert links(table, "max")["clamp.default"]["min"]["scalar"]


def test_operators_that_only_look_alike_are_not_linked(table):
    assert links(table, "greater_equal").keys() == {"ge.Scalar"} and not links(table, "greater")    # equal numbers
    assert not links(table, "relu6")                                                                # numbers above 6
    assert links(table, "reduce_min").keys() == {"quantile.scalar"}         # the most frequent number is another one
    assert links(table, "copy").keys() == {"clone.default"}                                     # an axis of size one
    assert links(table, "slice").keys() == {"narrow.default"}                                   # more than one axis
    assert links(table, "maxnum").keys() == {"fmax.default"} and "fmax.default" not in links(table, "max")      # NaN
    assert "batch_norm.default" in links(table, "batch_norm")       # its training form overwrites its inputs
    assert not any(entry["op"].startswith(("aten.new_empty", "aten.unique")) for entries in table[0].values()
                   for entry in entries)


def test_number_types_that_pytorch_refuses_are_listed(table):
    refused = {entry["op"]: entry.get("refuses") for entry in table[0]["reduce_max"]}
    assert refused == {"aten.max.dim": None, "aten.quantile.scalar": ["float16", "bfloat16"]}


def test_an_operator_that_crashes_does_not_stop_the_search(table):
    assert table[1] == ["aten.slow_conv3d.default"]


def test_an_operator_is_taken_apart_into_computations(table):
    pytest.importorskip("m2m")
    pytest.importorskip("expecttest")       # PyTorch's sample inputs
    from merlin.testgen.support.parts import operator_table

    rows = operator_table(table[0], table[2], {"aten.softmax.int", "aten.mm.default"}, processes=2)
    names = {op: [{step["computation"] for step in found} for found in row["lowerings"]] for op, row in rows.items()}
    assert rows["aten.mm.default"]["whole"] == ["matmul"] and all(found == {"matmul"} for found in names["aten.mm.default"])
    assert rows["aten.softmax.int"]["whole"] == []      # the names in ``table`` do not include it
    assert {"reduce_max", "exp", "reduce_sum", "div"} <= names["aten.softmax.int"][0]
