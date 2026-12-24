"""The ATen operators of a computation are found by what they compute, and the parts of an operator by lowering it."""

import pytest

torch = pytest.importorskip("torch")

from merlin.testgen.support.aten import aten_table, operators  # noqa: E402
from merlin.testgen.support.lowering import steps  # noqa: E402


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


def test_operators_that_take_the_names_of_axes_are_left_out():
    names = {operator.name for operator in operators()}
    assert {"aten.mean.dim", "aten.scatter.reduce", "aten.conv1d.padding"} <= names     # these take other strings, or none
    assert names.isdisjoint({"aten.mean.names_dim", "aten.sum.dim_DimnameList", "aten.sort.dimname", "aten.rename.default"})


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


class _Call(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *tensors):
        return self.function(*tensors)


def names(function, *tensors, **options):
    pytest.importorskip("m2m")
    from m2m.api import convert
    return [step["computation"] for step in steps(convert(_Call(function), tensors, **options).module)]


def test_a_rescaled_sum_is_named_on_both_sides_of_the_conversion():
    """1/1024 of a small number rounds to 0, so by its values the whole chain looks like the last operand."""
    def narrow(x, scale):
        return torch.clamp(torch.round(x.float() * scale), -128, 127).to(torch.int8)

    x = torch.arange(-8, 8, dtype=torch.int8).reshape(4, 4)
    found = names(lambda a, b: narrow(narrow(torch.relu(a.int()) * 3, 1 / 1024).int() + b.int(), 0.5), x, x)
    assert found.index("relu") < found.index("quantize") < found.index("lerp")       # (a + b) / 2


def test_a_reciprocal_of_a_computed_number_is_no_division():
    found = names(lambda x: torch.clamp_min(x.abs(), 0.1).reciprocal(), torch.randn(4, 4))
    assert "reciprocal" in found and "div" not in found


def test_channels_of_a_grouped_convolution_are_no_window():
    x, weight = torch.randn(1, 4, 8, 8), torch.randn(4, 1, 3, 3)
    assert "depthwise_conv_2d_nhwc_hwc" in names(
        lambda x, w: torch.nn.functional.conv2d(x, w, groups=4), x, weight, conv_lowering="direct")
    grouped = names(lambda x, w: torch.nn.functional.conv2d(x, w, groups=2), x, torch.randn(4, 2, 3, 3), conv_lowering="direct")
    assert not any(name and "conv" in name for name in grouped)
