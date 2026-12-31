"""A float matmul and an operation on each element go to the mapping that names them and has their format, at any size."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.normalize import normalize
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.compiler.pipeline import check, lower_prepared, round_sums
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.repository.forms import forms_of, region_form
from merlin.tools.cca.placed import publish
from merlin.verification import numerical
from merlin.verification.numerical import same_outputs
from merlin.verification.reference import evaluate, storage_dtype
from merlin.verification.tile import evaluator

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def loop(name, sources, result, body):
    """``%name``: ``body`` computes %r from %x and %y for each element of the result. The sources broadcast as in NumPy."""
    *shape, element = result.split("x")
    dims = [f"d{axis}" for axis in range(len(shape))]
    reads = [["0" if size == "1" else dim for size, dim in zip(sizes, dims[-len(sizes):])]
             for sizes in (kind.split("x")[:-1] for kind in sources.values())]
    maps = ", ".join(f"affine_map<({', '.join(dims)}) -> ({', '.join(read)})>" for read in (*reads, dims))
    arguments = "".join(f"%{value} : {kind.split('x')[-1]}, " for value, kind in zip("xy", sources.values()))
    return f"""
    %{name}_empty = tensor.empty() : tensor<{result}>
    %{name} = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{", ".join(['"parallel"'] * len(dims))}]}}
        ins({", ".join(f"%{source}" for source in sources)} : {", ".join(f"tensor<{kind}>" for kind in sources.values())})
        outs(%{name}_empty : tensor<{result}>) {{
    ^bb0({arguments}%unused : {element}):
      {body}
      linalg.yield %r : {element}
    }} -> tensor<{result}>"""


def matmul(b="", rounding="%r = arith.truncf %x : f32 to bf16"):
    """``(a @ w.T).T`` as PyTorch computes it for FP8 factors and a BF16 result, for each of the matrices of a batch ``b``.

    The weight is widened before its transpose. The sums are FP32 numbers, and rounded after theirs."""
    axis, order = ("b, ", "0, 2, 1") if b else ("", "1, 0")
    maps = ", ".join(f"affine_map<({axis}i, j, k) -> ({axis}{read})>" for read in ("i, k", "k, j", "i, j"))
    product, body = ("linalg.matmul", "") if not b else (
        f"""linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}""",
        """ {
    ^bb0(%x : f32, %y : f32, %sum : f32):
      %p = arith.mulf %x, %y : f32
      %r = arith.addf %p, %sum : f32
      linalg.yield %r : f32
    }""")
    sources = {"a": f"{b}5x40xf8E4M3FN", "w": f"{b}7x40xf8E4M3FN"}
    return sources, f"{b}7x5xbf16", f"""
    {loop("left", {"a": sources["a"]}, f"{b}5x40xf32", "%r = arith.extf %x : f8E4M3FN to f32")}
    {loop("wide", {"w": sources["w"]}, f"{b}7x40xbf16", "%r = arith.extf %x : f8E4M3FN to bf16")}
    %e0 = tensor.empty() : tensor<{b}40x7xbf16>
    %turned = linalg.transpose ins(%wide : tensor<{b}7x40xbf16>) outs(%e0 : tensor<{b}40x7xbf16>) permutation = [{order}]
    {loop("right", {"turned": f"{b}40x7xbf16"}, f"{b}40x7xf32", "%r = arith.extf %x : bf16 to f32")}
    %zero = arith.constant 0.0 : f32
    %zeros = tensor.splat %zero : tensor<{b}5x7xf32>
    %sums = {product} ins(%left, %right : tensor<{b}5x40xf32>, tensor<{b}40x7xf32>)
        outs(%zeros : tensor<{b}5x7xf32>){body} -> tensor<{b}5x7xf32>
    %e1 = tensor.empty() : tensor<{b}7x5xf32>
    %last = linalg.transpose ins(%sums : tensor<{b}5x7xf32>) outs(%e1 : tensor<{b}7x5xf32>) permutation = [{order}]
    {loop("out", {"last": f"{b}7x5xf32"}, f"{b}7x5xbf16", rounding)}"""


def lanes(body, *shapes, element="bf16"):
    """One loop over the elements of tensors of these shapes."""
    sources = {name: f"{shape}x{element}".lstrip("x") for name, shape in zip("ab", shapes)}
    return sources, sources["a"], loop("out", sources, sources["a"], body)


def program(sources, result, body):
    """A program whose argument %w is a stored weight."""
    kinds = {name: ' {prov.arg_kind = "parameter"}' if name == "w" else "" for name in sources}
    return FrontendProgram.from_prepared_ir("forward", f"""module {{
      func.func @forward({", ".join(f"%{name} : tensor<{kind}>{kinds[name]}" for name, kind in sources.items())}) -> tensor<{result}> {{
        {body}
        func.return %out : tensor<{result}>
      }}
    }}""")


def place(name, sources, result, body, plan=None, supports_region=None, exact=True, regions=()):
    """The design and the placed program, which computes the same numbers as the source, or only close ones if not ``exact``."""
    design, source = deepcopy(load_design(DESIGNS / name / "spec")), program(sources, result, body)
    design.software.update({"region_mappings": regions} if regions else {})
    lowered = lower_prepared(source, [design], plan, supports_region=supports_region, outlined=True)
    placed, rng = ir.parse(lowered.text), np.random.default_rng(3)
    inputs = [np.array(rng.normal(size=tuple(map(int, shape)))).astype(storage_dtype(element))
              for *shape, element in (kind.split("x") for kind in sources.values())]
    layouts = map(WeightLayout.from_record, lowered.record["normalized"]["weight_layouts"])
    (actual,), (expected,) = evaluate(placed, bind_layouts(list(layouts), inputs)), evaluate(source.module, inputs)
    report = same_outputs([expected], [actual])
    assert report["ok"] and report["outputs_bit_exact"] == [exact]
    assert ("rounded" in lowered.record) is not exact
    return design, placed


@pytest.mark.parametrize(("name", "mapping", "weight", "batch", "form"), [
    ("atlas", "mxu0_matmul", "7x40", "", "dispatch"), ("mx_gemmini", "projection", "40x7", "2x", "dispatch_batched")])
def test_a_float_matmul_is_an_ordinary_dispatch(name, mapping, weight, batch, form):
    """It takes the FP8 factors and returns rounded sums. The weight is stored as the mapping loads it, so nothing turns it on
    the host."""
    _, placed = place(name, *matmul(batch), supports_region=lambda region: region_form(region) == form)
    dispatch, = outlined.dispatches(placed)
    row, = forms_of(ir.print_generic(placed))
    assert (row["form"], dispatch.mapping) == (form, mapping)
    assert [str(kind) for kind in (*dispatch.call.operand_types, *dispatch.call.result_types)] == [
        f"tensor<{batch}{kind}>" for kind in ("5x40xf8E4M3FN", f"{weight}xf8E4M3FN", "5x7xbf16")]
    assert dispatch.call.operands[1] is ir.entry_function(placed).body.block.args[1]


def test_a_float_matmul_that_the_backend_refuses_is_not_rewritten():
    source, design = program(*matmul()), load_design(DESIGNS / "atlas/spec")
    refused = normalize(source, elementwise_designs=[design], supports_region=lambda region: False)
    assert refused.text == normalize(source).text != normalize(source, elementwise_designs=[design]).text


def test_a_float_matmul_that_needs_a_forbidden_instruction_stays_on_the_host(monkeypatch):
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    _, placed = place("mx_gemmini", *matmul())
    assert not outlined.dispatches(placed)


def test_a_copy_does_not_hide_the_transpose_of_a_factor():
    """PyTorch expands the factors of a batched product to the shape that they have already."""
    sources, result, body = matmul("2x")
    copy = loop("same", {"wide": "2x7x40xbf16"}, "2x7x40xbf16", "").replace("yield %r", "yield %x")
    body = body.replace("%e0 =", f"{copy}\n    %e0 =").replace("transpose ins(%wide :", "transpose ins(%same :")
    _, placed = place("atlas", {"a": sources["a"], "b": sources["w"]}, result, body.replace("%w ", "%b "))
    dispatch, = outlined.dispatches(placed)
    assert dispatch.call.operands[1] is ir.entry_function(placed).body.block.args[1]


def biased(kind, order=("sums", "c")):
    """A matmul of FP8 factors whose sums have this format, and the addition of a bias in FP32, in this order."""
    sources = {"a": "5x40xf8E4M3FN", "w": "40x7xf8E4M3FN", "c": "7xbf16"}
    widen = f"%r = arith.extf %x : f8E4M3FN to {kind}"
    value = dict(zip(order, ("%x", "%y")))
    add = [f"%c1 = arith.extf {value['c']} : bf16 to f32", f"%r = arith.addf {value['sums']}, %c1 : f32"]
    if kind == "bf16":
        add = [f"%s1 = arith.extf {value['sums']} : bf16 to f32", add[0], "%r = arith.addf %s1, %c1 : f32"]
    kinds = {"sums": f"5x7x{kind}", "c": sources["c"]}
    return sources, "5x7xbf16", f"""
      {loop("left", {"a": sources["a"]}, f"5x40x{kind}", widen)}
      {loop("right", {"w": sources["w"]}, f"40x7x{kind}", widen)}
      %zero = arith.constant 0.0 : {kind}
      %zeros = tensor.splat %zero : tensor<5x7x{kind}>
      %sums = linalg.matmul ins(%left, %right : tensor<5x40x{kind}>, tensor<40x7x{kind}>) outs(%zeros : tensor<5x7x{kind}>) -> tensor<5x7x{kind}>
      {loop("biased", {name: kinds[name] for name in order}, "5x7xf32", chr(10).join(add))}
      {loop("out", {"biased": "5x7xf32"}, "5x7xbf16", "%r = arith.truncf %x : f32 to bf16")}"""


@pytest.mark.parametrize(("name", "mappings", "kind", "order"), [
    ("atlas", ["mxu0_matmul", "bias"], "f32", ("sums", "c")), ("atlas", ["mxu0_matmul", "bias"], "f32", ("c", "sums")),
    ("mx_gemmini", ["projection", "add"], "bf16", ("sums", "c"))])
def test_the_bias_of_a_float_matmul_is_an_addition_of_its_own(name, mappings, kind, order):
    """PyTorch adds it to the FP32 sums and rounds once. The device rounds the sums as well, so the numbers differ a little.
    They are equal if the program rounds its sums too."""
    _, placed = place(name, *biased(kind, order), exact=kind == "bf16")
    assert [dispatch.mapping for dispatch in outlined.dispatches(placed)] == mappings


def test_a_program_with_rounded_sums_has_to_stay_close_to_pytorch(monkeypatch):
    """The later checks compare it with itself, also if a bound tile stands beside it."""
    source, designs, rng = program(*biased("f32")), [load_design(DESIGNS / "atlas/spec")], np.random.default_rng(3)
    inputs = [rng.normal(size=shape).astype(storage_dtype(kind))
              for shape, kind in (((5, 40), "f8E4M3FN"), ((40, 7), "f8E4M3FN"), ((7,), "bf16"))]
    golden, = evaluate(source.module, inputs)
    options = dict(check_level="final", evaluate_bound=evaluator(designs))
    for scale, refusal in ((2, pytest.raises(ValueError, match="too far from PyTorch")), (1, nullcontext())):
        data = numerical.ProgramData(inputs, [golden * golden.dtype.type(scale)], None, None)
        monkeypatch.setattr(numerical, "load_program", lambda *_, data=data, **__: data)
        with refusal:
            rounded, outputs, _ = round_sums(source, SimpleNamespace(path=None), designs, None, **options)
    normalized = normalize(rounded, elementwise_designs=designs)
    assert check(None, rounded, normalized, normalized.text, before=outputs, evaluate_bound=evaluator(designs))["ok"]


def test_a_placed_vector_operation_has_an_analysis(tmp_path):
    design, placed = place("atlas", *lanes("%r = arith.addf %x, %y : bf16", "5x7", "5x7"))
    path = tmp_path / "placed.mlir"
    path.write_text(ir.print_generic(placed))
    row, = publish(tmp_path / "analysis", path, [design])["dispatches"]
    assert (row["mapping"], row["elementwise"]["operation"]) == ("bias", "add")


def test_a_copying_region_leaves_the_transpose_that_a_float_matmul_reads():
    sources, result, body = matmul()
    stages = [{"role": role, "instruction": name, "controls": []} for role, name in (("load", "VLOAD"), ("store", "VSTORE"))]
    copies = {"transfer": {"inputs": "opaque", "terms": 1, "weights": [1, 1], "result": "opaque", "stages": stages}}
    _, placed = place("atlas", {"a": sources["a"], "b": sources["w"]}, result, body.replace("%w ", "%b "),
                      supports_region=lambda region: True, regions=copies)
    assert [dispatch.mapping for dispatch in outlined.dispatches(placed)] == ["mxu0_matmul", "transfer"]


def test_a_float_matmul_in_a_branch_is_placed():
    sources = {"a": "4x8xf8E4M3FN", "w": "8x4xf8E4M3FN", "other": "4x4xbf16"}
    widen, rounding = "%r = arith.extf %x : f8E4M3FN to f32", "%r = arith.truncf %x : f32 to bf16"
    _, placed = place("atlas", sources, sources["other"], f"""%taken = arith.constant true
    %out = scf.if %taken -> (tensor<4x4xbf16>) {{
      {loop("left", {"a": sources["a"]}, "4x8xf32", widen)}
      {loop("right", {"w": sources["w"]}, "8x4xf32", widen)}
      %zero = arith.constant 0.0 : f32
      %zeros = tensor.splat %zero : tensor<4x4xf32>
      %sums = linalg.matmul ins(%left, %right : tensor<4x8xf32>, tensor<8x4xf32>) outs(%zeros : tensor<4x4xf32>) -> tensor<4x4xf32>
      {loop("product", {"sums": "4x4xf32"}, sources["other"], rounding)}
      scf.yield %product : tensor<4x4xbf16>
    }} else {{
      scf.yield %other : tensor<4x4xbf16>
    }}""", plan={"schema": "merlin.plan", "placement": {"conditional": True}})
    dispatch, = outlined.dispatches(placed)
    assert dispatch.call.parent_op().name == "scf.if"


CLAMP = "%c = arith.constant {} : bf16\n%p = arith.cmpf ule, %x, %c : bf16\n%r = arith.select %p, %c, %x : bf16"
SCALED = """%c = arith.constant 1.10001 : f32
      %wide = arith.extf %x : bf16 to f32
      %p = arith.mulf %c, %wide : f32
      %r = arith.truncf %p : f32 to bf16"""
TWO = "%n = arith.negf %x : bf16\n%r = math.exp %n : bf16"
SHORT = "%n = arith.truncf %x : bf16 to f8E4M3FN\n%w = arith.extf %n : f8E4M3FN to bf16\n%r = math.exp %w : bf16"
LEAKY = """%c = arith.constant 0.0 : bf16
      %k = arith.constant 0.5 : bf16
      %p = arith.cmpf ogt, %x, %c : bf16
      %s = arith.mulf %x, %k : bf16
      %r = arith.select %p, %x, %s : bf16"""


@pytest.mark.parametrize(("name", "program", "mapping", "operands", "number"), [
    ("mx_gemmini", lanes("%r = arith.subf %y, %x : bf16", "2x5x7", "5x1"), "subtract", (1, 0), None),
    ("atlas", lanes("%r = arith.mulf %x, %x : bf16", "5x7"), "square", (0,), None),
    ("mx_gemmini", lanes(SCALED, "5x7"), "vpu_scalar", (0, None), 0x3f8d),
    ("mx_gemmini", lanes(CLAMP.format("0.0"), "5x7"), "maximum", (0, None), 0),
    ("atlas", lanes(CLAMP.format("0.0"), "5x7"), "relu", (0,), None),
    ("atlas", lanes(CLAMP.format("0.75"), "5x7"), "maximum", (0, None), 0x3f40),
    ("atlas", lanes(CLAMP.format("0.75").replace("ule", "ogt"), "5x7"), "minimum", (0, None), 0x3f40),
])
def test_an_operation_on_each_element_is_found_by_its_name(name, program, mapping, operands, number):
    """The numbers of the program are rounded to the format of the design, and a detour through FP32 changes nothing."""
    design, placed = place(name, *program)
    dispatch, = outlined.dispatches(placed)
    found = dispatch.elementwise(design)
    assert (dispatch.mapping, found.operands, found.immediate_bits) == (mapping, operands, number)


@pytest.mark.parametrize(("name", "program"), [
    ("atlas", matmul(rounding="%s = arith.addf %x, %x : f32\n%r = arith.truncf %s : f32 to bf16")),
    ("mx_gemmini", lanes("%r = arith.addf %x, %y : f8E4M3FN", "5x7", "5x7", element="f8E4M3FN")),
    ("atlas", lanes(SCALED.replace("1.10001", "-3.4028234663852886e+38"), "5x7")),
    ("atlas", lanes(TWO, "")),
    ("atlas", lanes(SHORT, "5x7")),
    ("atlas", lanes(LEAKY, "5x7")),
])
def test_another_format_or_name_stays_on_the_host(name, program):
    """The same holds for a number that is infinity in the format of the design, for two operations in one body, and for a number
    that loses bits on the way."""
    _, placed = place(name, *program)
    assert not outlined.dispatches(placed)


def test_a_loop_can_read_a_number_instead_of_a_tensor():
    sources, result, body = lanes("%r = arith.mulf %x, %y : bf16", "5x7", "")
    _, placed = place("mx_gemmini", {"a": sources["a"]}, result, "%n = arith.constant 0.5 : bf16" + body.replace(
        "%b : tensor<5x7xbf16>, tensor<bf16>", "%n : tensor<5x7xbf16>, bf16"))
    assert [dispatch.mapping for dispatch in outlined.dispatches(placed)] == ["vpu_scalar"]


def test_two_operations_can_read_one_widened_tensor():
    a, wide, exp, cos = {"a": "5x7xbf16"}, "5x7xf32", *(
        f"%p = math.{name} %x : f32\n%r = arith.truncf %p : f32 to bf16" for name in ("exp", "cos"))
    _, placed = place("atlas", a, a["a"], "".join((
        loop("wide", a, wide, "%r = arith.extf %x : bf16 to f32"),
        loop("first", {"wide": wide}, a["a"], exp), loop("second", {"wide": wide}, a["a"], cos),
        loop("out", {"first": a["a"], "second": a["a"]}, a["a"], "%r = arith.addf %x, %y : bf16"))))
    assert [dispatch.mapping for dispatch in outlined.dispatches(placed)] == ["exp", "cos", "bias"]
