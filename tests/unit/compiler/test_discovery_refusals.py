"""Discovery accounts for every contraction site: a region or a refusal that says why not."""

from copy import deepcopy
from pathlib import Path

import pytest

from merlin.compiler.discovery import discover
from merlin.compiler.placement import place
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
NAMES = ("gemmini", "mx_gemmini", "atlas")

# Op 3 is an f32 linalg.matmul; op 7 is a canonical i8 x i8 -> i32 generic contraction.
PROGRAM = """\
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<16x32xf32>, tensor<32x16xf32>, tensor<16x32xi8>, tensor<32x16xi8>) -> (tensor<16x16xf32>, tensor<16x16xi32>)}> ({
  ^bb0(%0: tensor<16x32xf32>, %1: tensor<32x16xf32>, %2: tensor<16x32xi8>, %3: tensor<32x16xi8>):
    %4 = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
    %5 = "tensor.empty"() : () -> tensor<16x16xf32>
    %6 = "linalg.fill"(%4, %5) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%a: f32, %b: f32):
      "linalg.yield"(%a) : (f32) -> ()
    }) : (f32, tensor<16x16xf32>) -> tensor<16x16xf32>
    %7 = "linalg.matmul"(%0, %1, %6) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%x: f32, %y: f32, %z: f32):
      %m = "arith.mulf"(%x, %y) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %s = "arith.addf"(%z, %m) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%s) : (f32) -> ()
    }) : (tensor<16x32xf32>, tensor<32x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    %8 = "arith.constant"() <{value = 0 : i32}> : () -> i32
    %9 = "tensor.empty"() : () -> tensor<16x16xi32>
    %10 = "linalg.fill"(%8, %9) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%c: i32, %d: i32):
      "linalg.yield"(%c) : (i32) -> ()
    }) : (i32, tensor<16x16xi32>) -> tensor<16x16xi32>
    %11 = "linalg.generic"(%2, %3, %10) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%16: i8, %17: i8, %18: i32):
      %19 = "arith.extsi"(%16) : (i8) -> i32
      %20 = "arith.extsi"(%17) : (i8) -> i32
      %21 = "arith.muli"(%19, %20) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %22 = "arith.addi"(%18, %21) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "linalg.yield"(%22) : (i32) -> ()
    }) : (tensor<16x32xi8>, tensor<32x16xi8>, tensor<16x16xi32>) -> tensor<16x16xi32>
    "func.return"(%7, %11) : (tensor<16x16xf32>, tensor<16x16xi32>) -> ()
  }) : () -> ()
}) : () -> ()
"""

FLOAT = {"root": 3, "code": "unsupported_float_contraction", "operation": "linalg.matmul"}


@pytest.fixture(scope="module")
def designs():
    return {name: load_design(DESIGNS / name / "spec") for name in NAMES}


def _accounted(report):
    return {r["ops"][0] for r in report["regions"]} | {r["root"] for r in report["refusals"]}


def test_every_site_has_a_region_or_a_refusal_on_each_design(designs):
    found = {name: discover(design, PROGRAM) for name, design in designs.items()}
    for report in found.values():
        assert _accounted(report) == {3, 7} and report["complete_for_rules"]
    # Gemmini keeps its region and its scaled-exit refusal; only the float site is new.
    assert [r["ops"] for r in found["gemmini"]["regions"]] == [[7]]
    assert found["gemmini"]["refusals"] == [FLOAT, {
        "root": 7, "start": 7, "exit": "scaled", "mapping": "matmul", "code": "unsupported_consumer", "at": 8,
        "operation": "func.return", "body": []}]
    for name in ("mx_gemmini", "atlas"):
        assert not found[name]["regions"]
        assert found[name]["refusals"] == [FLOAT, {
            "root": 7, "mappings": list(designs[name].software["mappings"]), "code": "no_readout_binding"}]


def test_noncanonical_and_empty_integer_contractions_are_refused(designs):
    gemmini = designs["gemmini"]
    unsigned_program = PROGRAM.replace('"arith.extsi"(%16)', '"arith.extui"(%16)')
    unsigned = discover(gemmini, unsigned_program)
    assert not unsigned["regions"]
    assert unsigned["refusals"][1:] == [
        {"root": 7, "code": "noncanonical_integer_contraction", "operation": "linalg.generic"}]
    placed = place(unsigned_program, [gemmini], {"automatic": {}})
    assert {**unsigned["refusals"][1], "unit": "gemmini"} in placed.search["refusals"]
    empty = discover(gemmini, PROGRAM.replace("16x32xi8", "0x32xi8").replace("16x16xi32", "0x16xi32"))
    assert not empty["regions"]
    assert empty["refusals"][1:] == [{"root": 7, "code": "unsupported_shape", "operation": "linalg.generic",
                                      "shapes": [[0, 32], [32, 16], [0, 16]]}]


def test_unmatched_readouts_and_designs_without_mappings_are_refused(designs):
    narrow = deepcopy(designs["gemmini"])
    del narrow.software["readout_bindings"]["matmul"]["scaled"]
    narrow.numerics["readouts"]["raw"]["output"] = narrow.isa["operations"]["store_sum"]["formats"][0]["y"] = "int20"
    assert discover(narrow, PROGRAM)["refusals"][1:] == [
        {"root": 7, "mapping": "matmul", "code": "no_supported_readout"}]
    bare = deepcopy(designs["gemmini"])
    bare.software["readout_bindings"], bare.software["mappings"] = {}, {}
    report = discover(bare, PROGRAM)
    assert report["refusals"] == [FLOAT, {"root": 7, "mappings": [], "code": "no_readout_binding"}]
    assert report["complete_for_rules"]


def test_placement_says_why_a_site_stays_on_the_host(designs):
    sites = {s["site"]: s for s in place(PROGRAM, [designs["gemmini"]]).record()["sites"]}
    assert sites["op3"]["why"] == "no unit has a legal region for it (gemmini: unsupported_float_contraction)"
    assert sites["op7"]["placed"] == "gemmini"
    sites = {s["site"]: s for s in place(PROGRAM, [designs["mx_gemmini"], designs["atlas"]]).record()["sites"]}
    assert sites["op7"]["why"] == ("no unit has a legal region for it "
                                   "(mx_gemmini: no_readout_binding; atlas: no_readout_binding)")


def test_a_product_is_placed_only_if_operations_do_it(designs):
    design = deepcopy(designs["gemmini"])
    for name in [name for name in design.isa["operations"] if name.startswith("tile_matmul")]:
        del design.isa["operations"][name]
    assert discover(design, PROGRAM)["refusals"][1:] == [{"root": 7, "mapping": "matmul", "code": "no_operation"}]
    assert {site["placed"] for site in place(PROGRAM, [design]).record()["sites"]} == {"host"}
