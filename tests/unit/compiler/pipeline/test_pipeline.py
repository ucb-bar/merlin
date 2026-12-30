"""From a bundle to placed MLIR: pipeline phases, plan choices, and bit-exact checks."""

from __future__ import annotations

import json
from hashlib import sha256
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import func
from xdsl.dialects.builtin import IntegerType, ModuleOp, TensorType
from xdsl.ir import Block, Region

from tests.assertions import raises

from merlin.contracts.structure import component_specs
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, structured
from merlin.compiler.normalize.fusion import contraction
from merlin.compiler.pipeline import TRANSFORMS, PlanError, load_plan, lower, lower_prepared, write
from merlin.compiler.placement import PlacementError
from merlin.compiler.placement.outlined import dispatches, verify
from merlin.contracts import load_design
from merlin.verification import reference

ROOT = Path(__file__).resolve().parents[4]
FIXTURES = ROOT / "tests" / "fixtures" / "frontend"
GEMMINI = load_design(ROOT / "examples" / "designs" / "gemmini" / "spec")


def _dispatches(text):
    return dispatches(ir.parse(text))


@pytest.mark.parametrize("spec", component_specs(ROOT / "examples/designs"), ids=lambda p: p.parent.name)
@pytest.mark.parametrize("fixture", ["int8", "attention-int8", "session-int8", "fp32"])
def test_every_contraction_a_unit_admits_is_dispatched_and_the_program_is_bit_exact(spec, fixture):
    design = load_design(spec)
    for result in lower(FIXTURES / fixture, [design]):
        census = verify(ir.parse(result.text))
        sites = result.placement["sites"]
        on_unit = [s for s in sites if s["placed"] == design.name]
        assert census["contractions"].get(design.name, 0) == len(on_unit)
        for site in sites:
            variants = [v for v in site["alternatives"] if v["unit"] == design.name]
            if variants:
                assert site["placed"] == design.name
                assert site["variant"] in {v["variant"] for v in variants}
            else:
                assert site["placed"] == "host" and site["why"]
        assert result.record["check"]["final"]["ok"]
        assert result.record["phases"][0] == "intake" and result.record["phases"][-1] == "check"


def test_stored_operands_are_resident_and_activation_products_are_not():
    (result,) = lower(FIXTURES / "attention-int8", [GEMMINI], check_level="none")
    resident = [list(op.attributes["resident"].get_values()) for op in _dispatches(result.text)]
    assert [1] in resident and [] in resident  # projections keep their weight; Q.K and P.V have none


def test_a_plan_keeps_a_site_on_the_host_and_the_program_stays_exact():
    (first,) = lower(FIXTURES / "int8", [GEMMINI], check_level="none")
    site = first.placement["sites"][0]["site"]
    plan = {"schema": "merlin.plan", "placement": {"sites": {site: "host"}}, "why": "test"}
    (result,) = lower(FIXTURES / "int8", [GEMMINI], plan)
    row = next(s for s in result.placement["sites"] if s["site"] == site)
    assert row["placed"] == "host" and row["why"] == "plan: host"
    assert len(_dispatches(result.text)) == len(_dispatches(first.text)) - 1
    assert result.record["check"]["final"]["ok"]


def test_no_preferred_unit_leaves_everything_on_the_host():
    (result,) = lower(FIXTURES / "int8", [GEMMINI], {"schema": "merlin.plan", "placement": {"units": []}})
    assert not _dispatches(result.text) and result.record["check"]["final"]["ok"]
    assert {s["why"] for s in result.placement["sites"]} == {"no preferred unit has a legal region for it"}


def test_transforms_run_in_plan_order_and_are_checked_each(tmp_path):
    plan = {"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate", "options": {"pointwise_only": True}},
                                                       {"pass": "layout.propagate"}]}
    (result,) = lower(FIXTURES / "attention-int8", [GEMMINI], plan, check_level="each", keep_stages=True)
    assert [(row["pass"], row["options"]["pointwise_only"]) for row in result.record["transforms"]] == [
        ("layout.propagate", True), ("layout.propagate", False)]
    assert all(row["ok"] for row in result.record["check"]["transforms"]) and result.record["check"]["final"]["ok"]
    write([result], tmp_path, plan)
    assert list(result.stages) == [
        "normalized", "transform-01-layout.propagate", "transform-02-layout.propagate", "transformed", "outlined"
    ]
    assert (tmp_path / result.name / "outlined.mlir").read_text() == result.stages["outlined"]
    for record in result.record["transforms"]:
        path = tmp_path / result.name / record["stage"]
        assert path.read_text() == result.stages[path.stem]
        assert record["output_sha256"] == sha256(path.read_bytes()).hexdigest()
        implementation = record["implementation"]
        assert implementation["origin"] == "merlin_library"
        path = ROOT / "lib" / "transformations" / "global-opt" / "layout" / "propagation.py"
        assert implementation["modules_sha256"]["merlin.compiler.global_opt.layout.propagation"] == (
            sha256(path.read_bytes()).hexdigest()
        )
    first, second = result.record["transforms"]
    assert first["input_sha256"] == sha256(result.stages["normalized"].encode()).hexdigest()
    assert first["output_sha256"] == second["input_sha256"]


def test_every_program_gets_scalar_cleanup_without_a_plan():
    from merlin.compiler.frontend.prepare import FrontendProgram

    source = """module {
      func.func @forward(%value: i32) -> i32 {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %upper = arith.constant 4 : index
        %init = arith.constant 2 : i32
        %sum = scf.for %i = %zero to %upper step %one iter_args(%acc = %init) -> (i32) {
          %factor = arith.addi %value, %init : i32
          %again = arith.addi %value, %init : i32
          %unused = arith.muli %again, %again : i32
          %next = arith.muli %acc, %factor : i32
          scf.yield %next : i32
        }
        return %sum : i32
      }
    }"""
    lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", source), [])
    cleanup = lowered.record["cleanup"]
    assert not lowered.record["transforms"] and cleanup["hoist-scalar-invariants"] >= 1
    assert "licm" in {row["rule"] for row in cleanup["scalar_witnesses"]}
    assert lowered.text.count('"arith.addi"') == lowered.text.count('"arith.muli"') == 1
    assert lowered.text.index('"arith.addi"') < lowered.text.index('"scf.for"') < lowered.text.index('"arith.muli"')
    for value in (2, 9, 2**31 - 1):
        inputs = [np.array(value, dtype=np.int32)]
        np.testing.assert_array_equal(reference.evaluate(ir.parse(lowered.text), inputs),
                                      reference.evaluate(ir.parse(source), inputs))


def test_scalar_rewrites_admit_a_truncation_only_without_overflow_flags():
    from merlin.compiler.global_opt.transforms.structural_rewrites import hoist_scalar_invariants

    module = ir.parse("""func.func @forward(%value: i32, %init: i8, %zero: index, %one: index, %upper: index) -> i8 {
      %sum = scf.for %i = %zero to %upper step %one iter_args(%acc = %init) -> (i8) {
        %wrapped = arith.trunci %value : i32 to i8
        %poison = arith.trunci %value overflow<nsw> : i32 to i8
        %step = arith.muli %wrapped, %poison : i8
        %next = arith.addi %acc, %step : i8
        scf.yield %next : i8
      }
      return %sum : i8
    }""")
    assert [(row.operation, row.rule) for row in hoist_scalar_invariants(module)] == [("arith.trunci", "licm")]
    loop = next(op for op in module.walk() if op.name == "scf.for")
    kept = [op.overflow_flags.data for op in loop.body.block.ops if op.name == "arith.trunci"]
    assert len(kept) == 1 and kept[0]  # the flagged one stays in the loop


def _hide_a_contraction(module, **options):
    """Stands in for a transform that breaks the rule at ``fusion.contraction``."""
    product = next(op for op in module.walk() if contraction(op))
    product.results[0].replace_all_uses_with(product.outputs[0])
    return {"rewrites": 1}


def test_a_transform_that_hides_a_contraction_is_declined(monkeypatch):
    monkeypatch.setitem(TRANSFORMS, "layout.propagate", replace(TRANSFORMS["layout.propagate"], apply=_hide_a_contraction))
    plan = {"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate"}]}
    (baseline,) = lower(FIXTURES / "fp32", [GEMMINI])
    (candidate,) = lower(FIXTURES / "fp32", [GEMMINI], plan, check_level="each", keep_stages=True)
    (declined,) = candidate.record["transforms"]
    assert declined["status"] == "declined" and "hides 1 contraction" in declined["reason"]
    assert declined["net_operations"] == 0 and declined["input_sha256"] == declined["output_sha256"]
    assert baseline.text == candidate.text


@pytest.mark.parametrize("target", ["gemmini", "atlas"])
def test_layout_propagation_improves_and_abstains_with_the_same_contract_on_each_target(target):
    design = load_design(ROOT / "examples" / "designs" / target / "spec")
    plan = {"schema": "merlin.plan", "transforms": [
        {"pass": "layout.propagate", "options": {"maximum_added_operations": 1}},
    ]}
    baseline, = lower(FIXTURES / "fp32", [design])
    candidate, = lower(FIXTURES / "fp32", [design], plan, check_level="each", keep_stages=True)
    declined, = candidate.record["transforms"]
    assert declined["status"] == "declined"
    assert declined["input_sha256"] == declined["output_sha256"]
    assert declined["net_operations"] == 0 and "budget" in declined["reason"]
    assert baseline.text == candidate.text
    assert candidate.stages["transform-01-layout.propagate"] == candidate.stages["normalized"]
    admitted_plan = {**plan, "transforms": [{"pass": "layout.propagate"}]}
    admitted, = lower(FIXTURES / "fp32", [design], admitted_plan, check_level="each", keep_stages=True)
    applied, = admitted.record["transforms"]
    assert applied["status"] == "applied" and applied["input_sha256"] != applied["output_sha256"]
    assert admitted.record["check"]["transforms"][0]["ok"] and admitted.record["check"]["final"]["ok"]


@pytest.mark.parametrize("plan,error", [
    ({"schema": "merlin.plan", "transforms": [{"pass": "fuse-everything"}]}, PlanError),
    ({"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate", "options": {"pointwise_only": 1}}]}, PlanError),
    ({"schema": "merlin.plan", "transforms": [{"pass": ["layout.propagate"]}]}, PlanError),
    ({"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate", "options": None}]}, PlanError),
    ({"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate", "options": {"maximum_added_operations": 0}}]}, PlanError),
    ({"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate", "options": {"reduction_channel_block": -1}}]}, PlanError),
    ({"schema": "merlin.plan", "phases": ["place"]}, PlanError),
    ({"schema": "merlin.plan", "placement": {"sites": {"no_such_site": "host"}}}, PlacementError),
    ({"schema": "merlin.plan", "placement": {"units": ["vector"]}}, PlacementError),
])
def test_a_plan_can_only_choose_what_the_pipeline_offers(plan, error):
    with pytest.raises(error):
        lower(FIXTURES / "int8", [GEMMINI], plan, check_level="none")


def test_a_variant_outside_the_legal_menu_is_refused():
    (first,) = lower(FIXTURES / "int8", [GEMMINI], check_level="none")
    site = first.placement["sites"][0]
    count = sum(1 for a in site["alternatives"] if a["unit"] == "gemmini")
    plan = {"schema": "merlin.plan", "placement": {"sites": {site["site"]: {"unit": "gemmini", "variant": count}}}}
    with raises(PlacementError, contains="not a legal alternative"):
        lower(FIXTURES / "int8", [GEMMINI], plan, check_level="none")


def test_the_artifacts_are_written_and_upstream_mlir_parses_the_interface(tmp_path):
    lowered = lower(FIXTURES / "session-int8", [GEMMINI], keep_stages=True)
    write(lowered, tmp_path, None)
    summary = json.loads((tmp_path / "lowering.json").read_text())
    assert set(summary["programs"]) == {r.name for r in lowered} and all(summary["programs"][n]["check"]
                                                                         for n in summary["programs"])
    assert json.loads((tmp_path / "plan.json").read_text()) == load_plan(None)
    for result in lowered:
        directory = tmp_path / result.name
        assert {p.name for p in directory.iterdir()} >= {"interface.mlir", "placement.json", "lowering.json",
                                                         "normalized.mlir"}
        try:
            from merlin.infra.toolchains import ToolNotFound, resolve

            mlir_opt = resolve("mlir-opt")
        except (ImportError, ToolNotFound):
            continue
        subprocess.run([str(mlir_opt.path), str(directory / "interface.mlir"),
                        "-o", str(tmp_path / "roundtrip.mlir")], check=True)


def _replace_once(text, old, new):
    assert old in text
    return text.replace(old, new, 1)


def test_the_interface_verifier_refuses_invalid_interfaces():
    (result,) = lower(FIXTURES / "int8", [GEMMINI], check_level="none")
    text = result.text
    verify(ir.parse(text), [GEMMINI])
    broken = {
        "units": _replace_once(text, "merlin.units", "test.units"),
        "unit": _replace_once(text, 'unit = "gemmini"', 'unit = "tpu"'),
        "body": _replace_once(text, '"arith.muli"', '"arith.addi"'),
    }
    for bad in broken.values():
        with pytest.raises(InterfaceError):
            verify(ir.parse(bad), [GEMMINI])


def _evaluate_body(inputs, emit):
    """Run the operations that ``emit`` adds for a placed body on ``inputs``."""
    block = Block(arg_types=[TensorType(IntegerType(value.itemsize * 8), value.shape) for value in inputs])
    result = emit(block, *block.args)
    block.add_op(func.ReturnOp(result))
    function = func.FuncOp("forward", ([arg.type for arg in block.args], [result.type]), Region(block))
    output, = reference.evaluate(ModuleOp([function]), inputs)
    return output.tolist()


def test_placed_bodies_round_half_to_even_and_wrap():
    acc = [np.array([[1, 3, -1, -300, 2**31 - 1]], np.int32)]
    relu, scaled = structured.relu, structured.scaled_readout
    # 0.5 -> 0, 1.5 -> 2, -0.5 -> -0
    assert _evaluate_body(acc, lambda block, x: scaled(block, x, 0.5)) == [[0, 2, 0, -128, 127]]
    assert _evaluate_body(acc, relu) == [[1, 3, 0, 0, 2**31 - 1]]
    assert _evaluate_body(acc, lambda block, x: scaled(block, relu(block, x), 0.5)) == [[0, 2, 0, 0, 127]]
    product = [np.full((1, 2), 127, np.int8), np.full((2, 1), 127, np.int8), np.array([2**31 - 1], np.int32)]
    assert _evaluate_body(product, lambda block, lhs, rhs, bias: structured.bias_add(
        block, structured.signed_dot(block, lhs, rhs), bias)) == [[2**31 - 1 + 2 * 127 * 127 - 2**32]]


def test_the_reference_interpreter_runs_an_interface_program():
    (result,) = lower(FIXTURES / "int8", [GEMMINI], check_level="none")
    module = reference.parse(result.text)
    function = next(op for op in module.walk() if op.name == "func.func")
    arguments = [np.zeros(arg.type.get_shape(), reference.storage_dtype(str(arg.type.get_element_type())))
                 for arg in function.body.blocks[0].args]
    assert reference.evaluate(module, arguments)


def _renamed(design, name):
    from dataclasses import replace

    views = ("software", "numerics", "isa", "application", "configuration")
    return replace(design, **{v: {**getattr(design, v), "target": name} for v in views
                              if getattr(design, v) is not None and "target" in getattr(design, v)})


def test_two_units_follow_the_preference_order_and_per_site_choices():
    other = _renamed(GEMMINI, "gemmini_b")
    (default,) = lower(FIXTURES / "int8", [GEMMINI, other], check_level="none")
    assert {s["placed"] for s in default.placement["sites"]} == {"gemmini"}
    assert set(default.placement["units"]) == {"gemmini", "gemmini_b"}
    first, *rest = (s["site"] for s in default.placement["sites"])
    plan = {"schema": "merlin.plan", "placement": {"units": ["gemmini_b", "gemmini"],
                                                      "sites": {first: {"unit": "gemmini", "variant": 0}}}}
    (result,) = lower(FIXTURES / "int8", [GEMMINI, other], plan)
    placed = {s["site"]: s["placed"] for s in result.placement["sites"]}
    assert placed == {first: "gemmini", **{site: "gemmini_b" for site in rest}}
    assert verify(ir.parse(result.text))["dispatches"] == {"gemmini": 1, "gemmini_b": len(rest)}
    assert result.record["check"]["final"]["ok"]
