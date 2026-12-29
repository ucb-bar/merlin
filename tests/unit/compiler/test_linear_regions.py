from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, builtin

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.pipeline import lower, lower_prepared
from merlin.compiler.placement.outlined import PLACEMENT, dispatches, verify
from merlin.contracts import load_design
from merlin.oot.grading import families
from merlin.oot.repository import forms
from merlin.oot.repository.manifest import PLACED, parse
from merlin.oot.repository.scaffold import manifest_for
from merlin.verification.reference import evaluate

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests/fixtures/frontend"
GEMMINI = load_design(ROOT / "examples/designs/gemmini/spec")


def declares(*rows):
    return lambda region: region.get("kind") != "region" or region["mapping"] in rows


ALL = declares(*GEMMINI.software["region_mappings"])


def place(source, supports=ALL, placement=None):
    plan = {"schema": "merlin.plan", "placement": placement or {}}
    return lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [GEMMINI], plan, supports_region=supports)


def regions(result):
    return [row for row in dispatches(ir.parse(result.text)) if row.is_region]


def assert_same_values(result, source, inputs):
    before, after = (evaluate(ir.parse(text), inputs) for text in (source, result.text))
    for got, want in zip(after, before, strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


def random_inputs(source):
    rng = np.random.default_rng(3)
    types = ir.entry_function(ir.parse(source)).function_type.inputs
    return [rng.integers(-128, 128, kind.get_shape()).astype({"i8": np.int8, "i32": np.int32, "f32": np.float32, "i1": bool}[
        str(kind.element_type)]) for kind in types]


def imported(function, *shapes, dtype="int8"):
    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert

    class Program(torch.nn.Module):
        def forward(self, *arguments):
            return function(torch, *arguments)

    return convert(Program(), tuple(torch.ones(shape, dtype=getattr(torch, dtype)) for shape in shapes)).mlir_text


@pytest.mark.parametrize("function,shapes,row,exit", [
    (lambda t, x: x.sum(1, dtype=t.int32), [(6, 5)], "accumulate", "raw"),
    (lambda t, x: x.cumsum(0, dtype=t.int32), [(6, 5)], "accumulate", "raw"),
    (lambda t, x: x[1:5, ::2], [(6, 5)], "transfer", "copy"),
    (lambda t, x: x.permute(2, 0, 1), [(2, 3, 4)], "transfer", "copy"),
    (lambda t, x, y: t.cat([x, y], 1), [(3, 4), (3, 2)], "transfer", "copy"),
    (lambda t, x, y: ((x.int() + y.int()).float() * 0.5).round().clamp(-128, 127).to(t.int8), [(6, 5), (6, 5)],
     "accumulate", "scaled"),
    (lambda t, x: x.view(3, 10), [(6, 5)], "transfer", "copy"),
    (lambda t, x, y: x @ y, [(6, 5), (5, 4)], "weighted_wide", "wrapped"),
    (lambda t, x: x.int() * 300, [(6, 5)], "weighted_wide", "raw"),
    (lambda t, x: x.int() * -(1 << 31), [(6, 5)], "weighted_wide", "raw"),
    (lambda t, x: x.expand(200, 4, 6).sum(0, dtype=t.int32), [(4, 6)], "weighted_wide", "raw"),
    (lambda t, x: t.full((2, 3), 7, dtype=t.int8), [(1,)], "transfer", "copy"),
], ids=["sum", "cumsum", "slice", "permute", "cat", "scaled_add", "view", "product", "large_factor", "least_factor", "many_copies", "full"])
def test_an_imported_linear_program_becomes_one_verified_dispatch(function, shapes, row, exit):
    source = imported(function, *shapes)
    result = place(source)
    dispatch, = regions(result)
    assert dispatch.mapping == row
    site, = result.placement["sites"]
    assert (site["kind"], site["alternatives"][1]["exit"]) == ("region", exit)
    assert verify(ir.parse(result.text), [GEMMINI]) == {"dispatches": {"gemmini": 1}, "contractions": {"gemmini": 0},
                                                       "host_ops": 0}
    assert_same_values(result, source, random_inputs(source))


@pytest.mark.parametrize("function,row", [
    (lambda t, x: x.sum(0), "accumulate"),
    (lambda t, x: x.cumsum(0), "accumulate"),
    (lambda t, x: x * 3, "weighted"),
], ids=["sum", "cumsum", "scaled"])
def test_a_sum_of_bools_becomes_one_verified_dispatch(function, row):
    source = imported(function, (6, 5), dtype="bool")
    result = place(source)
    assert verify(ir.parse(result.text), [GEMMINI]) == {
        "dispatches": {"gemmini": 1}, "contractions": {"gemmini": 0}, "host_ops": 0}
    dispatch, = regions(result)
    assert dispatch.mapping == row
    assert_same_values(result, source, random_inputs(source))


@pytest.mark.parametrize("function,shapes", [
    (lambda t, x, y: x.t().int() @ y.int(), [(5, 6), (5, 4)]),
    (lambda t, x, y: x.int() @ y.t().int(), [(6, 5), (4, 5)]),
    (lambda t, x, y: x[1:5, ::2].int() @ y.int(), [(6, 5), (3, 4)]),
    (lambda t, x, y, z: t.cat([x, y], 1).int() @ z.int(), [(3, 4), (3, 2), (6, 5)]),
], ids=["left", "right", "slice", "cat"])
def test_a_copy_that_feeds_a_product_leaves_the_host(function, shapes):
    source = imported(function, *shapes)
    result = place(source)
    assert verify(ir.parse(result.text), [GEMMINI])["host_ops"] == 0
    assert_same_values(result, source, random_inputs(source))


def test_a_sum_of_saturated_sums_is_a_region_of_its_own():
    def program(torch, x, y):
        def narrow(value):
            return value.round().clamp(-128, 127).to(torch.int8)

        total = narrow((x.int() + y.int()).float() * 0.5)
        return narrow(torch.nn.functional.adaptive_avg_pool2d(total.float(), (5, 5)))

    source = imported(program, (1, 3, 8, 8), (1, 3, 8, 8))
    result = place(source)
    assert [row.mapping for row in regions(result)] == ["accumulate", "accumulate"]
    assert result.record["interface"]["host_ops"] == 0
    assert_same_values(result, source, random_inputs(source))


def test_products_with_constant_matrices_may_form_a_region():
    source = imported(lambda t, x: t.nn.functional.interpolate(x[None].float(), scale_factor=2)[0].to(t.int8), (3, 4, 5))
    result = place(source)
    assert [row.mapping for row in regions(result)] == ["transfer"]
    assert result.record["interface"]["host_ops"] == 0
    assert_same_values(result, source, random_inputs(source))


def test_the_compiler_receives_no_captured_argument_names():
    source = """func.func @forward(%x: tensor<2x3xi8> {prov.arg_name = "x", prov.arg_kind = "input"},
      %y: tensor<2x3xi8> {prov.arg_name = "y", bufferization.writable = false}) -> tensor<2x3xi8> {
      return %x : tensor<2x3xi8>
    }"""
    placed = ir.entry_function(ir.parse(place(source).text))
    assert [list(entry.data) for entry in placed.arg_attrs] == [[], ["bufferization.writable"]]
    placed = ir.entry_function(ir.parse(place(source.replace(", bufferization.writable = false", "")).text))
    assert placed.arg_attrs is None


CHAIN = """func.func @forward(%x: tensor<4x6xi8>, %y: tensor<4x6xi8>) -> (tensor<6x4xf32>, tensor<4x6xi32>) {
  %e = tensor.empty() : tensor<4x6xi32>
  %sum = linalg.generic {indexing_maps = [affine_map<(a,b) -> (a,b)>, affine_map<(a,b) -> (a,b)>,
      affine_map<(a,b) -> (a,b)>], iterator_types = ["parallel", "parallel"]}
      ins(%x, %y : tensor<4x6xi8>, tensor<4x6xi8>) outs(%e : tensor<4x6xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %p = arith.extsi %a : i8 to i32
    %q = arith.extsi %b : i8 to i32
    %r = arith.addi %p, %q : i32
    linalg.yield %r : i32
  } -> tensor<4x6xi32>
  %f = tensor.empty() : tensor<4x6xf32>
  %curve = linalg.generic {indexing_maps = [affine_map<(a,b) -> (a,b)>, affine_map<(a,b) -> (a,b)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%sum : tensor<4x6xi32>) outs(%f : tensor<4x6xf32>) {
  ^bb0(%a: i32, %o: f32):
    %p = arith.sitofp %a : i32 to f32
    %q = math.tanh %p : f32
    linalg.yield %q : f32
  } -> tensor<4x6xf32>
  %flat = tensor.collapse_shape %curve [[0, 1]] : tensor<4x6xf32> into tensor<24xf32>
  %same = tensor.expand_shape %flat [[0, 1]] output_shape [4, 6] : tensor<24xf32> into tensor<4x6xf32>
  %g = tensor.empty() : tensor<6x4xf32>
  %turned = linalg.transpose ins(%same : tensor<4x6xf32>) outs(%g : tensor<6x4xf32>) permutation = [1, 0]
  return %turned, SECOND : tensor<6x4xf32>, tensor<4x6xi32>
}"""
ALONE = CHAIN.replace(", SECOND", "").replace(", tensor<4x6xi32>) {", ") {").replace(
    ": tensor<6x4xf32>, tensor<4x6xi32>\n}", ": tensor<6x4xf32>\n}")


@pytest.mark.parametrize("source", [CHAIN.replace("SECOND", "%sum"), ALONE], ids=["shared_sum", "private_sum"])
def test_a_nonlinear_operation_separates_two_regions(source):
    result = place(source)
    summed, turned = regions(result)
    assert (summed.mapping, turned.mapping) == ("accumulate", "transfer")
    assert "math.tanh" not in "".join(op.name for row in (summed, turned) for op in row.block.walk())
    assert_same_values(result, source, random_inputs(source))


def test_only_declared_rows_are_offered():
    source = CHAIN.replace("SECOND", "%sum")
    assert [row.mapping for row in regions(place(source, declares("transfer")))] == ["transfer"]
    assert not regions(place(source, declares())) and not regions(place(source, None))
    host = place(source, placement={"sites": {row["site"]: "host" for row in place(source).placement["sites"]}})
    assert not regions(host)
    assert_same_values(host, source, random_inputs(source))


def test_a_reshape_of_a_computed_value_stays_in_place():
    source = """func.func @forward(%x: tensor<4x6xf32>) -> tensor<24xf32> {
      %e = tensor.empty() : tensor<4x6xf32>
      %y = linalg.generic {indexing_maps = [affine_map<(a,b) -> (a,b)>, affine_map<(a,b) -> (a,b)>],
          iterator_types = ["parallel", "parallel"]} ins(%x : tensor<4x6xf32>) outs(%e : tensor<4x6xf32>) {
      ^bb0(%a: f32, %o: f32):
        %q = math.tanh %a : f32
        linalg.yield %q : f32
      } -> tensor<4x6xf32>
      %flat = tensor.collapse_shape %y [[0, 1]] : tensor<4x6xf32> into tensor<24xf32>
      return %flat : tensor<24xf32>
    }"""
    assert not regions(place(source))


def contraction_sites(result):
    return [{key: value for key, value in site.items() if key != "op"} for site in result.placement["sites"]
            if site["kind"] != "region"]


@pytest.mark.parametrize("fixture", ["int8", "attention-int8"])
def test_regions_leave_every_contraction_placement_alone(fixture):
    baseline, = lower(FIXTURES / fixture, [GEMMINI], check_level="none")
    result, = lower(FIXTURES / fixture, [GEMMINI], supports_region=ALL)
    assert regions(result) and result.record["check"]["final"]["ok"]
    assert contraction_sites(result) == contraction_sites(baseline)


@pytest.mark.parametrize("automatic", [{}, {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}],
                         ids=["default", "automatic"])
def test_a_direct_convolution_keeps_its_views_even_when_the_program_also_reads_them(automatic):
    module = ir.parse(families.conv_program({"c": 3, "f": 5, "kernel": 3, "stride": 2, "h": 7, "w": 9}))
    entry = ir.entry_function(module)
    product = next(op for op in entry.body.block.ops if ir.integer_contraction(op))
    entry.body.block.last_op.operands = [*entry.body.block.last_op.operands, *product.inputs]
    entry.update_function_type()
    source = ir.print_generic(module)
    result = place(source, placement=automatic)
    convolution, = [row for row in dispatches(ir.parse(result.text)) if not row.is_region]
    assert convolution.schedule == "direct_convolution"
    assert_same_values(result, source, random_inputs(source))


def test_an_existing_manifest_places_programs_as_if_the_design_declared_no_regions():
    manifest = parse(manifest_for(GEMMINI.name, "xdsl", ["tile", "isa"], input=PLACED))
    software = {key: value for key, value in GEMMINI.software.items() if key != "region_mappings"}
    software["readout_bindings"] = {"matmul": software["readout_bindings"]["matmul"]}
    before = replace(GEMMINI, software=software)

    def supports(region):
        return forms.supports_region(manifest, region)

    for fixture in ("int8", "attention-int8"):
        old, new = (lower(FIXTURES / fixture, [design], check_level="none", supports_region=supports)[0]
                    for design in (before, GEMMINI))
        assert new.text == old.text.replace(before.sha256, GEMMINI.sha256)
    unstated, = lower(FIXTURES / "int8", [GEMMINI], check_level="none", tile_mappings=())
    assert not regions(unstated)


@pytest.mark.parametrize("change", ["mapping", "metadata", "body"])
def test_verification_reads_the_body_and_no_attribute(change):
    module = ir.parse(place(CHAIN.replace("SECOND", "%sum")).text)
    dispatch = next(row for row in dispatches(module) if row.is_region and row.mapping == "accumulate")
    verify(module, [GEMMINI])
    if change == "body":
        add = next(op for op in dispatch.block.walk() if isinstance(op, arith.AddiOp))
        add.parent.insert_op_before(product := arith.MuliOp(*add.operands), add)
        add.results[0].replace_all_uses_with(product.results[0])
    else:
        extra = {"mapping": "transfer"} if change == "mapping" else {"exit": "raw"}
        attributes = dict(dispatch.attributes) | {key: builtin.StringAttr(value) for key, value in extra.items()}
        dispatch.function.attributes[PLACEMENT] = builtin.DictionaryAttr(attributes)
    with pytest.raises(InterfaceError):
        verify(module, [GEMMINI])


def test_a_conditional_branch_places_its_own_regions():
    source = """func.func @forward(%p: i1, %x: tensor<4x6xi8>, %y: tensor<6x4xi8>) -> tensor<6x4xi8> {
      %r = scf.if %p -> (tensor<6x4xi8>) {
        %e = tensor.empty() : tensor<6x4xi8>
        %t = linalg.transpose ins(%x : tensor<4x6xi8>) outs(%e : tensor<6x4xi8>) permutation = [1, 0]
        scf.yield %t : tensor<6x4xi8>
      } else {
        scf.yield %y : tensor<6x4xi8>
      }
      return %r : tensor<6x4xi8>
    }"""
    result = place(source, placement={"conditional": True})
    dispatch, = regions(result)
    assert dispatch.mapping == "transfer"
    rng = np.random.default_rng(3)
    arrays = [rng.integers(-128, 128, shape, dtype=np.int8) for shape in ((4, 6), (6, 4))]
    for taken in (True, False):
        assert_same_values(result, source, [np.array(taken), *arrays])
