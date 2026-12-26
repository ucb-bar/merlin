"""Steps of a program and products of FP8 numbers become the operations that the ISA of a design lists."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError
from merlin.compiler.pipeline import _error, lower_prepared
from merlin.compiler.placement import outlined
from merlin.compiler.placement.products import exact_products
from merlin.contracts import load_design
from merlin.contracts.isa.realize import _RULES, TOLERANCE, Device
from merlin.contracts.numerics.computations import REFERENCES
from merlin.oot.repository import forms
from merlin.verification.reference import evaluate, storage_dtype

DESIGNS = {name: load_design(Path(__file__).resolve().parents[3] / "examples/designs" / name / "spec")
           for name in ("atlas", "gemmini", "mx_gemmini")}
WHOLE = "affine_map<(r, c) -> (r, c)>"


def program(arguments, body, result, element="bf16"):
    """A program of ``linalg`` whose lines are ``body``. ``%e`` is an empty 6x40."""
    return FrontendProgram.from_prepared_ir("forward", f"""
    func.func @forward({arguments}) -> {result} {{
      %zero = arith.constant 0.0 : {element}
      %e = tensor.empty() : tensor<6x40xbf16>
      {body}
    }}""")


def loop(result, inputs, output, maps, kinds, compute):
    names, types = zip(*inputs, strict=True)
    numbers = ", ".join(f"%x{i}: {t.split('x')[-1][:-1]}" for i, t in enumerate(types))
    return f"""{result} = linalg.generic {{indexing_maps = [{", ".join(maps)}],
        iterator_types = [{", ".join(f'"{kind}"' for kind in kinds)}]}} ins({", ".join(names)} : {", ".join(types)})
        outs({output[0]} : {output[1]}) {{
      ^bb0({numbers}, %y: bf16):
        {compute}
        linalg.yield %r : bf16
      }} -> {output[1]}"""


SOFTMAX = program("%x: tensor<6x40xbf16>", f"""
      %lowest = arith.constant 0xFF80 : bf16
      %n = tensor.empty() : tensor<6xbf16>
      %low = linalg.fill ins(%lowest : bf16) outs(%n : tensor<6xbf16>) -> tensor<6xbf16>
      %none = linalg.fill ins(%zero : bf16) outs(%n : tensor<6xbf16>) -> tensor<6xbf16>
      {loop("%top", [("%x", "tensor<6x40xbf16>")], ("%low", "tensor<6xbf16>"), [WHOLE, "affine_map<(r, c) -> (r)>"],
            ("parallel", "reduction"), "%r = arith.maximumf %x0, %y : bf16")}
      {loop("%p", [("%x", "tensor<6x40xbf16>"), ("%top", "tensor<6xbf16>")], ("%e", "tensor<6x40xbf16>"),
            [WHOLE, "affine_map<(r, c) -> (r)>", WHOLE], ("parallel",) * 2,
            "%d = arith.subf %x0, %x1 : bf16 %r = math.exp %d : bf16")}
      {loop("%sum", [("%p", "tensor<6x40xbf16>")], ("%none", "tensor<6xbf16>"), [WHOLE, "affine_map<(r, c) -> (r)>"],
            ("parallel", "reduction"), "%r = arith.addf %x0, %y : bf16")}
      {loop("%out", [("%p", "tensor<6x40xbf16>"), ("%sum", "tensor<6xbf16>")], ("%e", "tensor<6x40xbf16>"),
            [WHOLE, "affine_map<(r, c) -> (r)>", WHOLE], ("parallel",) * 2, "%r = arith.divf %x0, %x1 : bf16")}
      return %out : tensor<6x40xbf16>""", "tensor<6x40xbf16>")
SILU = program("%x: tensor<6x40xbf16>", f"""
      {loop("%out", [("%x", "tensor<6x40xbf16>")], ("%e", "tensor<6x40xbf16>"), [WHOLE] * 2, ("parallel",) * 2,
            "%one = arith.constant 1.0 : bf16 %m = arith.negf %x0 : bf16 %p = math.exp %m : bf16 %s = arith.addf %p, %one : bf16 "
            "%i = arith.divf %one, %s : bf16 %r = arith.mulf %x0, %i : bf16")}
      return %out : tensor<6x40xbf16>""", "tensor<6x40xbf16>")


def product(m, k, n):
    """The program that PyTorch gives for a product of two FP8 matrices."""
    def widened(name, rows, columns):
        kind = f"tensor<{rows}x{columns}x"
        return f"""%{name}e = tensor.empty() : {kind}f32>
      %{name}w = linalg.generic {{indexing_maps = [{WHOLE}, {WHOLE}], iterator_types = ["parallel", "parallel"]}}
          ins(%{name} : {kind}f8E4M3FN>) outs(%{name}e : {kind}f32>) {{
        ^bb0(%u: f8E4M3FN, %v: f32):
          %r = arith.extf %u : f8E4M3FN to f32
          linalg.yield %r : f32
        }} -> {kind}f32>"""

    return program(f"%a: tensor<{m}x{k}xf8E4M3FN>, %b: tensor<{k}x{n}xf8E4M3FN>", f"""
      {widened("a", m, k)}
      {widened("b", k, n)}
      %pe = tensor.empty() : tensor<{m}x{n}xf32>
      %none = linalg.fill ins(%zero : f32) outs(%pe : tensor<{m}x{n}xf32>) -> tensor<{m}x{n}xf32>
      %p = linalg.matmul ins(%aw, %bw : tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>)
          outs(%none : tensor<{m}x{n}xf32>) -> tensor<{m}x{n}xf32>
      return %p : tensor<{m}x{n}xf32>""", f"tensor<{m}x{n}xf32>", "f32")


def placed(source, design, **options):
    result = lower_prepared(source, [design], **options)
    return ir.parse(result.text), result.placement


def test_each_rule_computes_what_it_says():
    rng = np.random.default_rng(0)

    def value(term, known):
        if not isinstance(term, tuple):
            return known.get(term, term)
        reduction = {"axes": (1,)} if term[0].startswith("reduce_") else {}
        return REFERENCES[term[0]](*(value(part, known) for part in term[1:]), **reduction)

    for name, ways in _RULES.items():
        for parameters, body in ways:
            known = {one: rng.uniform(0.1, 3, (4, 50)) for one in parameters if isinstance(one, str)}
            np.testing.assert_allclose(value(body, known), value((name, *parameters), known), rtol=1e-9, atol=1e-12, err_msg=name)


@pytest.mark.parametrize(("source", "design", "expected"), [
    # One operation of MX-Gemmini subtracts, exponentiates and adds up. Atlas has no such operation.
    (SOFTMAX, "mx_gemmini", ["vpu_rmax", "vpu_expsum_broadcast", "vpu_rcp", "vpu_mul_broadcast"]),
    # Its exponential is wrong for a large negative number, so the operand is limited first.
    (SOFTMAX, "atlas", ["row_max", "sub", "maximum", "exp", "row_sum", "reciprocal", "mul"]),
    (SILU, "mx_gemmini", ["vpu_muls", "vpu_exp", "vpu_adds", "vpu_rcp", "vpu_mul"]),
    (SILU, "atlas", ["mul", "maximum", "exp", "add", "reciprocal", "mul"]),
    (SILU, "gemmini", []),      # it computes with integers
])
def test_the_listed_operations_do_a_program(source, design, expected):
    module, placement = placed(source, DESIGNS[design])
    assert [row["operation"] for row in placement.get("operations", [])] == expected
    x = np.random.default_rng(1).normal(size=(6, 40)).astype(storage_dtype("bf16"))
    (want,), (found,) = evaluate(source.module, [x]), evaluate(module, [x])
    assert _error(want, found) < (0.02 if expected else 1e-30)


@pytest.mark.parametrize("design", ["atlas", "mx_gemmini"])
def test_a_product_of_any_size_becomes_tiles_with_the_arithmetic_of_the_array(design):
    source = product(33, 65, 5)
    module, placement = placed(source, DESIGNS[design])
    assert len(placement["bound_tiles"]) == 2 * 3 * 1
    # Tiles without a seed are the same function. With one, the first tile of a sum takes no seed and the others do.
    assert len({row.function for row in outlined.dispatches(module) if row.is_tile}) == (2 if design == "atlas" else 1)
    rng = np.random.default_rng(2)
    arguments = [rng.normal(size=shape).astype(storage_dtype("f8E4M3FN")) for shape in ((33, 65), (65, 5))]
    want, = evaluate(source.module, arguments)
    assert _error(want, evaluate(exact_products(module, [DESIGNS[design]]), arguments)[0]) < 0.01
    assert _error(want, evaluate(module, arguments)[0]) < TOLERANCE


def test_no_limit_and_no_change_of_format_stays_between_two_operations():
    """A limit on a value inside of a loop, limits in a loop of their own before FP8, and FP32 that only lives across a reshape."""
    wide, flat, small = "tensor<6x40xf32>", "tensor<240xf32>", "tensor<240xf8E4M3FN>"
    line, kinds = "affine_map<(i) -> (i)>", ("parallel",) * 2

    def convert(result, source, kind, output, maps, compute):
        return loop(result, [(source, kind)], (f"{result}_e", output), maps, kinds[:len(maps[0].split(")")[0].split(","))],
                    compute).replace("%y: bf16", f"%y: {output.rpartition('x')[2][:-1]}").replace(
                        "linalg.yield %r : bf16", f"linalg.yield %r : {output.rpartition('x')[2][:-1]}")

    source = program("%x: tensor<6x40xbf16>", f"""
      %w_e = tensor.empty() : {wide} %l_e = tensor.empty() : {flat} %q_e = tensor.empty() : {small}
      %one = arith.constant 1.0 : bf16
      {loop("%a", [("%x", "tensor<6x40xbf16>")], ("%e", "tensor<6x40xbf16>"), [WHOLE] * 2, kinds,
            "%h = arith.constant -0.5 : bf16 %s = arith.addf %x0, %one : bf16 %c = arith.cmpf olt, %s, %h : bf16 "
            "%m = arith.select %c, %h, %s : bf16 %r = math.exp %m : bf16")}
      {convert("%w", "%a", "tensor<6x40xbf16>", wide, [WHOLE] * 2, "%r = arith.extf %x0 : bf16 to f32")}
      %f = tensor.collapse_shape %w [[0, 1]] : {wide} into {flat}
      {convert("%l", "%f", flat, flat, [line] * 2, "%lo = arith.constant -448.0 : f32 %hi = arith.constant 448.0 : f32 "
               "%c = arith.cmpf olt, %x0, %lo : f32 %s = arith.select %c, %lo, %x0 : f32 %d = arith.cmpf ogt, %s, %hi : f32 "
               "%r = arith.select %d, %hi, %s : f32")}
      {convert("%q", "%l", flat, small, [line] * 2, "%r = arith.truncf %x0 : f32 to f8E4M3FN")}
      return %q : {small}""", small)
    module, placement = placed(source, DESIGNS["atlas"])
    assert [row["operation"] for row in placement["operations"]] == ["add", "maximum", "maximum", "exp", "pack"]
    assert not [op for op in ir.entry_function(module).walk() if op.name == "linalg.generic"]


def converted(before, after, turned=False):
    """x * before goes to FP8, and the result comes back and is multiplied by ``after``, in loops of their own."""
    kind, flat, small = "tensor<6x40xbf16>", "tensor<240xbf16>", "tensor<240xf8E4M3FN>"
    line = ["affine_map<(i) -> (i)>"] * 2
    return program(f"%x: {kind}", f"""
      %fe = tensor.empty() : {flat} %qe = tensor.empty() : {small}
      {loop("%a", [("%x", kind)], ("%e", kind), [WHOLE] * 2, ("parallel",) * 2,
            f"%c = arith.constant {before} : bf16 %r = arith.mulf %x0, %c : bf16")}
      %f = tensor.collapse_shape %a [[0, 1]] : {kind} into {flat}
      {loop("%q", [("%f", flat)], ("%qe", small), line, ("parallel",),
            "%lo = arith.constant -448.0 : bf16 %hi = arith.constant 448.0 : bf16 %m = arith.maximumf %x0, %lo : bf16 "
            "%n = arith.minimumf %m, %hi : bf16 %r = arith.truncf %n : bf16 to f8E4M3FN").replace("%y: bf16", "%y: f8E4M3FN").replace(
                "yield %r : bf16", "yield %r : f8E4M3FN")}
      {loop("%out", [("%q", small)], ("%fe", flat), line, ("parallel",),
            f"%w = arith.extf %x0 : f8E4M3FN to bf16 %c = arith.constant {after} : bf16 %r = arith.mulf %w, %c : bf16")}
      return %out : {flat}""", flat)


@pytest.mark.parametrize(("before", "after", "expected"), [
    (0.125, 16.0, [("pack", ["whole", 8.0]), ("unpack", ["whole", 16.0])]),
    # A scale of the device is a positive power of two.
    (0.75, -2.0, [("mul", ["whole", 0.75]), ("pack", ["whole"]), ("unpack", ["whole"]), ("mul", ["whole", -2.0])])])
def test_a_conversion_does_the_multiplication_next_to_it(before, after, expected):
    source = converted(before, after)
    module, placement = placed(source, DESIGNS["atlas"])
    assert [(row["operation"], row["operands"]) for row in placement["operations"]] == expected
    x = (np.random.default_rng(1).normal(size=(6, 40)) * 2.0 ** np.arange(-20, 20)).astype(storage_dtype("bf16"))
    (want,), (found,) = evaluate(source.module, [x]), evaluate(module, [x])
    np.testing.assert_array_equal(want, found)


def test_a_compiler_only_gets_the_operations_that_it_lists():
    manifest = SimpleNamespace(accepts=("dispatch_operation",), isa_operations=("vpu_rmax",), tile_mappings=())
    _, placement = placed(SOFTMAX, DESIGNS["mx_gemmini"], supports_region=lambda region: forms.supports_region(manifest, region))
    assert [row["operation"] for row in placement["operations"]] == ["vpu_rmax"]


def test_the_body_of_an_operation_has_to_compute_what_its_attributes_say():
    module, _ = placed(SILU, DESIGNS["atlas"])
    row = next(row for row in outlined.dispatches(module) if row.mapping == "exp")
    text = ir.print_generic(module)
    assert text.count('"math.exp"') == 1
    with pytest.raises(InterfaceError, match="does not compute exp"):
        outlined.verify(ir.parse(text.replace('"math.exp"', '"math.exp2"')), [DESIGNS["atlas"]])
    with pytest.raises(InterfaceError, match="no operation"):       # MX-Gemmini calls it vpu_exp
        from merlin.compiler.interface.operation import check

        check(row.step(), Device(DESIGNS["mx_gemmini"]))
