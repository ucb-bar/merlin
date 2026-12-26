"""Steps of a program and products of FP8 numbers become the operations that the ISA of a design lists."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.operation import Step
from merlin.compiler.interface.product import Product, evaluator
from merlin.compiler.pipeline import _error, lower_prepared
from merlin.compiler.placement import operations, outlined
from merlin.contracts import load_design
from merlin.contracts.isa.realize import _RULES, TOLERANCE, Device
from merlin.contracts.numerics.computations import REFERENCES
from merlin.oot.grading.operation_programs import program as operation_program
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


def product(m, k, n, computed=False):
    """The program that PyTorch gives for a product of two FP8 matrices. The second one can be the sum of two matrices."""
    def widened(name, rows, columns):
        kind = f"tensor<{rows}x{columns}x"
        return f"""%{name}e = tensor.empty() : {kind}f32>
      %{name}w = linalg.generic {{indexing_maps = [{WHOLE}, {WHOLE}], iterator_types = ["parallel", "parallel"]}}
          ins(%{name} : {kind}f8E4M3FN>) outs(%{name}e : {kind}f32>) {{
        ^bb0(%u: f8E4M3FN, %v: f32):
          %r = arith.extf %u : f8E4M3FN to f32
          linalg.yield %r : f32
        }} -> {kind}f32>"""

    given, second = f"%b: tensor<{k}x{n}xf8E4M3FN>", ""
    if computed:
        shape = f"tensor<{k}x{n}x"
        given = f"%f: {shape}bf16>, %g: {shape}bf16>"
        second = f"""%se = tensor.empty() : {shape}bf16>
      {loop("%s", [("%f", f"{shape}bf16>"), ("%g", f"{shape}bf16>")], ("%se", f"{shape}bf16>"), [WHOLE] * 3, ("parallel",) * 2,
            "%r = arith.addf %x0, %x1 : bf16")}
      %qe = tensor.empty() : {shape}f8E4M3FN>
      %b = linalg.generic {{indexing_maps = [{WHOLE}, {WHOLE}], iterator_types = ["parallel", "parallel"]}}
          ins(%s : {shape}bf16>) outs(%qe : {shape}f8E4M3FN>) {{
        ^bb0(%u: bf16, %v: f8E4M3FN):
          %r = arith.truncf %u : bf16 to f8E4M3FN
          linalg.yield %r : f8E4M3FN
        }} -> {shape}f8E4M3FN>"""
    return program(f"%a: tensor<{m}x{k}xf8E4M3FN>, {given}", f"""
      {second}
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


@pytest.mark.parametrize("compute", [
    "%l = arith.constant 0.0 : bf16 %h = arith.constant 100.0 : bf16 %m = arith.maximumf %x0, %l : bf16 %r = arith.minimumf %m, %h : bf16",
    "%h = arith.constant 80.0 : bf16 %m = arith.minimumf %x0, %h : bf16 %r = math.exp %m : bf16",
    "%c = arith.constant 1.0e-10 : bf16 %o = arith.constant 1.0 : bf16 %p = math.exp %x0 : bf16 %s = arith.addf %p, %c : bf16 "
    "%r = arith.divf %o, %s : bf16"])
def test_a_large_limit_and_a_small_sum_stay(compute):
    source = program("%x: tensor<6x40xbf16>", f"""
      {loop("%out", [("%x", "tensor<6x40xbf16>")], ("%e", "tensor<6x40xbf16>"), [WHOLE] * 2, ("parallel",) * 2, compute)}
      return %out : tensor<6x40xbf16>""", "tensor<6x40xbf16>")
    x = np.linspace(-300, 300, 240).reshape(6, 40).astype(storage_dtype("bf16"))
    for design in ("atlas", "mx_gemmini"):
        module, placement = placed(source, DESIGNS[design])
        (want,), (found,) = evaluate(source.module, [x]), evaluate(module, [x])
        assert placement["operations"]
        np.testing.assert_allclose(found.astype(float), want.astype(float), rtol=0.02, atol=2.0**-126)


def test_a_lerp_is_placed_as_a_whole_after_other_loops():
    """PyTorch writes it with a comparison, in FP32 and in several loops. No design compares numbers."""
    kind, wide = "tensor<6x40xbf16>", "tensor<6x40xf32>"

    def one(name, inputs, compute, result=wide):
        return loop(name, inputs, ("%e" if result == kind else "%m" if "i1" in result else "%w", result), [WHOLE] * (len(inputs) + 1),
                    ("parallel",) * 2, compute).replace("%y: bf16", f"%y: {result[12:-1]}").replace(
                        "yield %r : bf16", f"yield %r : {result[12:-1]}")

    def widened(name):
        return one(f"%{name}f", [(f"%{name}", kind)], "%r = arith.extf %x0 : bf16 to f32")

    source = program(f"%x: {kind}, %b: {kind}, %t: {kind}", f"""
      %w = tensor.empty() : {wide} %m = tensor.empty() : tensor<6x40xi1>
      {one("%a", [("%x", kind)], "%r = math.exp %x0 : bf16", kind)}
      {widened("a")} {widened("b")} {widened("t")}
      {one("%far", [("%tf", wide)], "%h = arith.constant 0.5 : f32 %p = math.absf %x0 : f32 %r = arith.cmpf oge, %p, %h : f32",
           "tensor<6x40xi1>")}
      {one("%out", [("%far", "tensor<6x40xi1>"), ("%tf", wide), ("%af", wide), ("%bf", wide)],
           "%o = arith.constant 1.0 : f32 %d = arith.subf %x3, %x2 : f32 %l = arith.subf %x1, %o : f32 "
           "%p = arith.select %x0, %l, %x1 : f32 %s = arith.select %x0, %x3, %x2 : f32 %q = arith.mulf %p, %d : f32 "
           "%z = arith.addf %q, %s : f32 %r = arith.truncf %z : f32 to bf16", kind)}
      return %out : {kind}""", kind)
    module, placement = placed(source, DESIGNS["atlas"])
    assert sorted(row["operation"] for row in placement["operations"]) == ["add", "exp", "maximum", "mul", "sub"]
    assert "arith.select" not in ir.print_generic(module)
    x = np.random.default_rng(1).normal(size=(3, 6, 40)).astype(storage_dtype("bf16"))
    (want,), (found,) = evaluate(source.module, [*x]), evaluate(module, [*x])
    assert _error(want, found) < 0.02


@pytest.mark.parametrize(("step", "takes"), [
    (Step("mul", ("mul",), (2.0, (0, 1)), 3, 40, ("bf16", "bf16")), [(3, 40)]),
    (Product((1, 5, 4, 7), True, ("f8E4M3FN", "bf16")), [(5, 7), (4, 7)]),
    (Product((3, 5, 4, 7), False, ("f8E4M3FN", "bf16")), [(3, 5, 7), (3, 7, 4)])])
def test_a_placed_function_says_what_it_computes(step, takes):
    row, = outlined.dispatches(ir.parse(operation_program(DESIGNS["atlas"], [step])))
    assert row.step() == step
    assert [kind.get_shape() for kind in row.function.function_type.inputs] == takes


@pytest.mark.parametrize(("design", "computed", "transposed"), [
    ("atlas", False, True),         # the array reads the second factor row by row as columns, and a weight can lie like that
    ("atlas", True, False),         # the device turns a factor that the program computes
    ("mx_gemmini", False, False)])
def test_a_product_of_any_size_is_one_call(design, computed, transposed):
    source, rng = product(33, 65, 5, computed), np.random.default_rng(2)
    module, placement = placed(source, DESIGNS[design])
    row, = [row for row in placement["operations"] if row["operation"] == "matmul"]
    assert [row[key] for key in ("products", "m", "n", "k", "transposed")] == [1, 33, 5, 65, transposed]
    arguments = [rng.normal(size=(33, 65)).astype(storage_dtype("f8E4M3FN"))] + [
        rng.normal(size=(65, 5)).astype(storage_dtype("bf16" if computed else "f8E4M3FN")) for _ in range(1 + computed)]
    want, = evaluate(source.module, arguments)
    assert _error(want, evaluate(module, arguments)[0]) < 0.005          # rounded once, to BF16
    assert _error(want, evaluate(module, arguments, evaluate_bound=evaluator(module, DESIGNS[design]))[0]) < TOLERANCE


def test_products_of_a_batch_are_one_call():
    kinds = [f"tensor<3x{shape}x" for shape in ("5x7", "7x4", "5x4")]
    wide = "".join(f"""%{name}e = tensor.empty() : {kind}f32>
      %{name}w = linalg.generic {{indexing_maps = [affine_map<(p, r, c) -> (p, r, c)>, affine_map<(p, r, c) -> (p, r, c)>],
          iterator_types = ["parallel", "parallel", "parallel"]}} ins(%{name} : {kind}f8E4M3FN>) outs(%{name}e : {kind}f32>) {{
        ^bb0(%u: f8E4M3FN, %v: f32):
          %r = arith.extf %u : f8E4M3FN to f32
          linalg.yield %r : f32
        }} -> {kind}f32>
      """ for name, kind in zip("ab", kinds))
    source = program(f"%a: {kinds[0]}f8E4M3FN>, %b: {kinds[1]}f8E4M3FN>", f"""{wide}
      %pe = tensor.empty() : {kinds[2]}f32>
      %none = linalg.fill ins(%zero : f32) outs(%pe : {kinds[2]}f32>) -> {kinds[2]}f32>
      %p = linalg.generic {{indexing_maps = [affine_map<(p, r, c, k) -> (p, r, k)>, affine_map<(p, r, c, k) -> (p, k, c)>,
          affine_map<(p, r, c, k) -> (p, r, c)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}
          ins(%aw, %bw : {kinds[0]}f32>, {kinds[1]}f32>) outs(%none : {kinds[2]}f32>) {{
        ^bb0(%u: f32, %v: f32, %w: f32):
          %m = arith.mulf %u, %v : f32
          %r = arith.addf %w, %m : f32
          linalg.yield %r : f32
        }} -> {kinds[2]}f32>
      return %p : {kinds[2]}f32>""", f"{kinds[2]}f32>", "f32")
    module, placement = placed(source, DESIGNS["atlas"])
    assert [(row["products"], row["m"], row["n"], row["k"]) for row in placement["operations"]] == [(3, 5, 4, 7)]
    arguments = [np.random.default_rng(3).normal(size=(3, *shape)).astype(storage_dtype("f8E4M3FN")) for shape in ((5, 7), (7, 4))]
    want, = evaluate(source.module, arguments)
    assert _error(want, evaluate(module, arguments)[0]) < 0.005
    assert _error(want, evaluate(module, arguments, evaluate_bound=evaluator(module, DESIGNS["atlas"]))[0]) < TOLERANCE


def test_a_product_that_the_compiler_does_not_accept_stays_on_the_host():
    module, placement = placed(product(33, 65, 5), DESIGNS["mx_gemmini"], supports_region=lambda region: region["mapping"] != "matmul")
    site, = placement["sites"]
    assert not outlined.dispatches(module) and site["why"].endswith("(mx_gemmini: backend_capability)")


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


def rounded_to_fp8(result, value):
    """A loop that rounds a 6x40 to FP8, without limits. ``%small`` is an empty one."""
    made = loop(result, [(value, "tensor<6x40xbf16>")], ("%small", "tensor<6x40xf8E4M3FN>"), [WHOLE] * 2, ("parallel",) * 2,
                "%r = arith.truncf %x0 : bf16 to f8E4M3FN")
    return made.replace("%y: bf16", "%y: f8E4M3FN").replace("%r : bf16", "%r : f8E4M3FN")


def test_the_whole_program_is_not_cleaned_up_for_each_scale(monkeypatch):
    """That takes quadratic time."""
    kind, small, cleaned = "tensor<6x40xbf16>", "tensor<6x40xf8E4M3FN>", []
    clean = operations._Selection.remove_unused
    monkeypatch.setattr(operations._Selection, "remove_unused", lambda self: (cleaned.append(self), clean(self)))
    pairs = "\n".join(
        loop(f"%a{i}", [("%x", kind)], ("%e", kind), [WHOLE] * 2, ("parallel",) * 2,
             f"%c = arith.constant {0.5 ** i} : bf16 %r = arith.mulf %x0, %c : bf16") + "\n" + rounded_to_fp8(f"%q{i}", f"%a{i}")
        for i in range(1, 6))
    types = ", ".join([small] * 5)
    source = program(f"%x: {kind}", f"""%small = tensor.empty() : {small}
      {pairs}
      return %q1, %q2, %q3, %q4, %q5 : {types}""", f"({types})")
    rows = operations.select(ir.parse(source.prepared_text), [DESIGNS["atlas"]])
    assert [row["operands"] for row in rows] == [["whole", 2.0 ** i] for i in range(1, 6)]
    assert len(cleaned) < 5


def test_a_rounding_to_fp8_stays_when_the_design_has_no_operation_for_it():
    kind, small = "tensor<6x40xbf16>", "tensor<6x40xf8E4M3FN>"
    source = program(f"%x: {kind}", f"""%small = tensor.empty() : {small}
      {rounded_to_fp8("%q", "%x")}
      {loop("%out", [("%q", small)], ("%e", kind), [WHOLE] * 2, ("parallel",) * 2, "%r = arith.extf %x0 : f8E4M3FN to bf16")}
      return %q, %out : {small}, {kind}""", f"({small}, {kind})")
    module, _ = placed(source, DESIGNS["mx_gemmini"])
    x = np.random.default_rng(1).normal(size=(6, 40)).astype(storage_dtype("bf16"))
    for want, found in zip(evaluate(source.module, [x]), evaluate(module, [x]), strict=True):
        np.testing.assert_array_equal(want, found)


@pytest.mark.parametrize("design", ["atlas", "mx_gemmini"])
def test_a_tensor_without_axes_is_an_operand(design):
    """Such as a temperature that a model has learned."""
    kind = "tensor<6x40xbf16>"
    source = program(f"%x: {kind}, %t: tensor<bf16>", f"""
      %out = linalg.generic {{
          indexing_maps = [{WHOLE}, affine_map<(r, c) -> ()>, {WHOLE}], iterator_types = ["parallel", "parallel"]}}
          ins(%x, %t : {kind}, tensor<bf16>) outs(%e : {kind}) {{
        ^bb0(%u: bf16, %v: bf16, %y: bf16):
          %r = arith.mulf %u, %v : bf16
          linalg.yield %r : bf16
        }} -> {kind}
      return %out : {kind}""", kind)
    module, placement = placed(source, DESIGNS[design])
    assert [row["computation"] for row in placement["operations"]] == [["mul"]]
    arguments = [np.random.default_rng(1).normal(size=shape).astype(storage_dtype("bf16")) for shape in ((6, 40), ())]
    (want,), (found,) = evaluate(source.module, arguments), evaluate(module, arguments)
    np.testing.assert_array_equal(want, found)


@pytest.mark.parametrize(("compute", "expected"), [
    ("%c = arith.constant -3.40282347e+38 : f32 %p = arith.mulf %w, %c : f32", ["mul"]),       # what hides a place from attention
    ("%c = arith.constant 1.0e-39 : f32 %p = arith.divf %w, %c : f32", [])])        # 1 / c is beyond FP32
def test_a_number_beyond_the_format_of_the_device(compute, expected):
    kind = "tensor<6x40xbf16>"
    source = program(f"%x: {kind}", f"""
      {loop("%out", [("%x", kind)], ("%e", kind), [WHOLE] * 2, ("parallel",) * 2,
            f"%w = arith.extf %x0 : bf16 to f32 {compute} %r = arith.truncf %p : f32 to bf16")}
      return %out : {kind}""", kind)
    module, placement = placed(source, DESIGNS["atlas"])
    assert [row["operation"] for row in placement.get("operations", [])] == expected
    x = np.resize([0.0, 0.5, 0.125], (6, 40)).astype(storage_dtype("bf16"))
    (want,), (found,) = evaluate(source.module, [x]), evaluate(module, [x])
    np.testing.assert_allclose(found.astype(np.float64), want.astype(np.float64), rtol=0.01)


def test_a_transpose_of_widened_numbers_keeps_their_format():
    source = program("%x: tensor<40x6xbf16>, %z: tensor<6x40xbf16>", f"""
      %a = tensor.empty() : tensor<40x6xf32>
      %w = linalg.generic {{indexing_maps = [{WHOLE}, {WHOLE}], iterator_types = ["parallel", "parallel"]}}
          ins(%x : tensor<40x6xbf16>) outs(%a : tensor<40x6xf32>) {{
        ^bb0(%u: bf16, %v: f32):
          %r = arith.extf %u : bf16 to f32
          linalg.yield %r : f32
        }} -> tensor<40x6xf32>
      %b = tensor.empty() : tensor<6x40xf32>
      %t = linalg.transpose ins(%w : tensor<40x6xf32>) outs(%b : tensor<6x40xf32>) permutation = [1, 0]
      {loop("%out", [("%t", "tensor<6x40xf32>"), ("%z", "tensor<6x40xbf16>")], ("%e", "tensor<6x40xbf16>"), [WHOLE] * 3, ("parallel",) * 2,
            "%v = arith.extf %x1 : bf16 to f32 %s = arith.addf %x0, %v : f32 %r = arith.truncf %s : f32 to bf16")}
      return %out : tensor<6x40xbf16>""", "tensor<6x40xbf16>")
    module, placement = placed(source, DESIGNS["atlas"])
    assert [row["operation"] for row in placement["operations"]] == ["add"]
    arguments = [np.random.default_rng(1).normal(size=shape).astype(storage_dtype("bf16")) for shape in ((40, 6), (6, 40))]
    (want,), (found,) = evaluate(source.module, arguments), evaluate(module, arguments)
    np.testing.assert_array_equal(want, found)


def test_a_compiler_only_gets_the_operations_that_it_lists():
    manifest = SimpleNamespace(accepts=("dispatch_operation",), isa_operations=("vpu_rmax",))
    _, placement = placed(SOFTMAX, DESIGNS["mx_gemmini"], supports_region=lambda region: forms.supports_region(manifest, region))
    assert [row["operation"] for row in placement["operations"]] == ["vpu_rmax"]
    manifest = SimpleNamespace(accepts=("dispatch_operation",), isa_operations=("mul", "pack", "unpack"), conversion_scales=False)
    _, placement = placed(converted(0.125, 16.0), DESIGNS["atlas"], supports_region=lambda region: forms.supports_region(manifest, region))
    assert [row["operation"] for row in placement["operations"]] == ["mul", "pack", "unpack", "mul"]


def test_an_operation_without_a_form_in_mlir_leaves_its_step_to_the_host():
    source = program("%x: tensor<6x40xbf16>", f"""
      {loop("%out", [("%x", "tensor<6x40xbf16>")], ("%e", "tensor<6x40xbf16>"), [WHOLE] * 2, ("parallel",) * 2,
            "%w = arith.extf %x0 : bf16 to f32 %c = arith.constant 0.70710678118654757 : f32 %h = arith.constant 0.5 : f32 "
            "%o = arith.constant 1.0 : f32 %u = arith.mulf %w, %c : f32 %z = math.erf %u : f32 %p = arith.addf %z, %o : f32 "
            "%q = arith.mulf %p, %h : f32 %t = arith.mulf %w, %q : f32 %r = arith.truncf %t : f32 to bf16")}
      return %out : tensor<6x40xbf16>""", "tensor<6x40xbf16>")
    atlas = DESIGNS["atlas"]
    rows = {**atlas.isa["operations"], "gelu": {**atlas.isa["operations"]["tanh"], "kind": "gelu"}}
    texts = [ir.print_generic(placed(source, design)[0]) for design in (atlas, replace(atlas, isa={**atlas.isa, "operations": rows}))]
    assert "math.erf" in texts[1] and "gelu" not in texts[1]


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


def test_a_loop_that_adds_up_a_row_by_itself_stays_on_the_host():
    module = ir.parse(FrontendProgram.from_prepared_ir("forward", """
    func.func @forward(%x: tensor<4x8xf32>) -> tensor<4xf32> {
      %e = tensor.empty() : tensor<4xf32>
      %sums = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>], iterator_types = ["parallel"]} outs(%e : tensor<4xf32>) {
      ^bb0(%y: f32):
        %i = linalg.index 0 : index
        %first = arith.constant 0 : index
        %one = arith.constant 1 : index
        %end = arith.constant 8 : index
        %zero = arith.constant 0.0 : f32
        %sum = scf.for %j = %first to %end step %one iter_args(%before = %zero) -> (f32) {
          %a = tensor.extract %x[%i, %j] : tensor<4x8xf32>
          %after = arith.addf %before, %a : f32
          scf.yield %after : f32
        }
        linalg.yield %sum : f32
      } -> tensor<4xf32>
      return %sums : tensor<4xf32>
    }""").prepared_text)
    assert operations.select(module, [DESIGNS["gemmini"]], integers=True) == []
