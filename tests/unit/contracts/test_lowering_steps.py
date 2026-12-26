"""A lowered program is taken apart into the computations of the list."""

import pytest

from merlin.compiler.linalg.linalg_mlir import parse_mlir_text
from merlin.compiler.discovery.steps import flow, steps

E = "tensor<4x6xf32>"


def loop(operands, body, maps=("(i, j) -> (i, j)", "(i, j) -> (i, j)"), loops="parallel, parallel", name="%r", out=E,
         start="%empty", kind="f32"):
    """One linalg.generic. ``operands`` is {argument: (value, type)}."""
    maps = ", ".join(f"affine_map<{amap}>" for amap in maps)
    kinds = ", ".join(f'"{loop.strip()}"' for loop in loops.split(","))
    values, types = (", ".join(row[i] for row in operands.values()) for i in (0, 1))
    given = "".join(f"%{key}: f32, " for key in operands)
    return (f"{name} = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{kinds}]}} ins({values} : {types}) "
            f"outs({start} : {out}) {{\n^bb0({given}%acc: {kind}):\n{body}\n}} -> {out}\n")


def found(body, arguments=f"%x: {E}", result=E):
    text = (f"func.func @forward({arguments}) -> {result} {{\n%empty = tensor.empty() : {E}\n%zero = arith.constant 0.0 : f32\n"
            f"%one = arith.constant 1.0 : f32\n%two = arith.constant 2.0 : f32\n{body}return %r : {result}\n}}")
    return steps(parse_mlir_text(text))


def names(steps):
    return [(step["computation"], names(step["made_of"])) if "made_of" in step else step["computation"] for step in steps]


X = {"a": ("%x", E)}


def test_operations_that_together_compute_an_entry_of_the_list_are_one_step():
    clamp = """%c = arith.cmpf olt, %a, %one : f32
%low = arith.select %c, %one, %a : f32
%d = arith.cmpf ogt, %low, %two : f32
%y = arith.select %d, %two, %low : f32
linalg.yield %y : f32"""
    assert names(found(loop(X, clamp))) == [("clamp", [("max", ["less", "select"]), ("min", ["greater", "select"])])]


def test_results_close_to_zero_do_not_all_look_the_same():
    body = "%small = arith.constant 1.0e-12 : f32\n%s = arith.addf %a, %two : f32\n%y = arith.mulf %s, %small : f32\nlinalg.yield %y : f32"
    assert names(found(loop(X, body))) == ["add", "mul"]


def test_an_expression_may_cross_loops():
    first = loop(X, "%n = arith.negf %a : f32\n%y = math.exp %n : f32\nlinalg.yield %y : f32", name="%e")
    second = loop({"b": ("%e", E)}, "%s = arith.addf %b, %one : f32\n%y = arith.divf %one, %s : f32\nlinalg.yield %y : f32")
    assert names(found(first + second)) == [("sigmoid", ["negf", "exp", "add", ("reciprocal", ["div"])])]
    after = loop(X, "%y = arith.addf %a, %two : f32\nlinalg.yield %y : f32", name="%m") + first.replace("ins(%x", "ins(%m")
    assert names(found(after + second)) == ["add", ("sigmoid", ["negf", "exp", "add", ("reciprocal", ["div"])])]
    # A reader of the transposed values needs the first loop on its own.
    third = loop({"b": ("%e", E)}, "linalg.yield %b : f32", maps=["(i, j) -> (j, i)", "(i, j) -> (i, j)"])
    assert names(found(first + third)) == ["negf", "exp", "transpose"]


MULTIPLY = "%p = arith.mulf %a, %b : f32\n%y = arith.addf %acc, %p : f32\nlinalg.yield %y : f32"


@pytest.mark.parametrize(("left", "right", "result", "loops", "name"), [
    ("(m, n, k) -> (m, k)", "(m, n, k) -> (k, n)", "(m, n, k) -> (m, n)", "parallel, parallel, reduction", "matmul"),
    ("(g, m, n, k) -> (g, m, k)", "(g, m, n, k) -> (g, k, n)", "(g, m, n, k) -> (g, m, n)",
     "parallel, parallel, parallel, reduction", "batch_matmul"),
    ("(n, c, h, w, f, y, x) -> (n, c, h + y, 2 * w + x)", "(n, c, h, w, f, y, x) -> (f, c, y, x)",
     "(n, c, h, w, f, y, x) -> (n, f, h, w)", "parallel, reduction, parallel, parallel, parallel, reduction, reduction",
     "conv_2d_nhwc_hwcf"),
])
def test_contractions_are_named_by_their_loops(left, right, result, loops, name):
    shapes = ["x".join("4" * amap.partition("->")[2].count(",") + "4") + "xf32" for amap in (left, right, result)]
    left_type, right_type, out = (f"tensor<{shape}>" for shape in shapes)
    fill = f"%start = tensor.splat %zero : {out}\n"
    operands = {"a": ("%x", left_type), "b": ("%w", right_type)}
    body = loop(operands, MULTIPLY, (left, right, result), loops, out=out, start="%start")
    assert names(found(fill + body, f"%x: {left_type}, %w: {right_type}", out)) == [name]


def test_the_position_of_the_largest_element():
    body = f"""%low = arith.constant -1.0e+38 : f32
%v0 = tensor.splat %low : tensor<4xf32>
%i = arith.constant 0 : i64
%p0 = tensor.splat %i : tensor<4xi64>
%v, %r = linalg.generic {{indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>, affine_map<(i, j) -> (i)>],
  iterator_types = ["parallel", "reduction"]}} ins(%x : {E}) outs(%v0, %p0 : tensor<4xf32>, tensor<4xi64>) {{
^bb0(%a: f32, %best: f32, %at: i64):
%j = linalg.index 1 : index
%here = arith.index_cast %j : index to i64
%more = arith.cmpf ogt, %a, %best : f32
%value = arith.select %more, %a, %best : f32
%place = arith.select %more, %here, %at : i64
linalg.yield %value, %place : f32, i64
}} -> (tensor<4xf32>, tensor<4xi64>)
"""
    assert names(found(body, result="tensor<4xi64>")) == ["reduce_max", "argmax"]


def test_the_flow_says_where_the_operands_of_each_operation_come_from():
    square = "tensor<4x4xf32>"
    text = f"""func.func @forward(%x: {square}, %w: {square}) -> {square} {{
%empty = tensor.empty() : {square}
{loop({"a": ("%x", square)}, "%y = math.exp %a : f32 linalg.yield %y : f32", name="%e", out=square)}
%t = linalg.transpose ins(%e : {square}) outs(%empty : {square}) permutation = [1, 0]
%r = linalg.matmul ins(%t, %w : {square}, {square}) outs(%empty : {square}) -> {square}
return %r : {square}
}}"""
    assert [(names(own), sources) for own, sources in flow(parse_mlir_text(text))] == [
        (["exp"], {None}), (["transpose"], {0}), (["matmul"], {1, None})]


def test_what_has_no_name_in_the_list_stays_visible():
    assert found(loop(X, '%y = "math.digamma"(%a) : (f32) -> f32\nlinalg.yield %y : f32')) == [
        {"computation": None, "mlir": "math.digamma"}]
