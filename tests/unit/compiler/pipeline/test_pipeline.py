"""From a bundle to merlin_iface: fixed phases, plan-steered choices, and the bit-exact check."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.normalize.fusion import contraction
from merlin.compiler.pipeline import TRANSFORMS, PlanError, load_plan, lower, write
from merlin.compiler.placement import PlacementError
from merlin.contracts import load_design
from merlin.verification import reference
from merlin.verification.interface import commit, matmul

ROOT = Path(__file__).resolve().parents[4]
FIXTURES = ROOT / "tests" / "fixtures" / "frontend"
GEMMINI = load_design(ROOT / "examples" / "designs" / "gemmini" / "spec")


def _dispatches(text):
    function = ir.entry_function(ir.parse(text))
    return [op for op in function.body.block.ops if ir.op_name(op) == "merlin_iface.dispatch"]


@pytest.mark.parametrize("fixture", ["int8", "attention-int8", "session-int8", "fp32"])
def test_every_contraction_a_unit_admits_is_dispatched_and_the_program_is_bit_exact(fixture):
    for result in lower(FIXTURES / fixture, [GEMMINI]):
        census = verify(ir.parse(result.text))
        sites = result.placement["sites"]
        on_unit = [s for s in sites if s["placed"] == "gemmini"]
        assert census["contractions"].get("gemmini", 0) == len(on_unit)
        assert all(s["kind"] == "integer" for s in on_unit)
        assert all(s["placed"] == "host" and s["why"] for s in sites if s["kind"] == "float")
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
        "normalized", "transform-01-layout.propagate", "transform-02-layout.propagate", "transformed"
    ]
    for record in result.record["transforms"]:
        path = tmp_path / result.name / record["stage"]
        assert path.read_text() == result.stages[path.stem]


def _hide_a_contraction(module, **options):
    """Stands in for a transform that breaks the rule at ``fusion.contraction``."""
    product = next(op for op in module.walk() if contraction(op))
    product.results[0].replace_all_uses_with(product.outputs[0])
    return {"rewrites": 1}


@pytest.mark.parametrize("options,apply,reason", [
    ({"maximum_added_operations": 1}, None, "budget"),
    ({}, _hide_a_contraction, "hides 1 contraction"),
])
def test_a_declined_transform_preserves_the_previous_module(monkeypatch, options, apply, reason):
    if apply is not None:
        monkeypatch.setitem(TRANSFORMS, "layout.propagate", replace(TRANSFORMS["layout.propagate"], apply=apply))
    plan = {"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate", "options": options}]}
    (baseline,) = lower(FIXTURES / "fp32", [GEMMINI])
    (candidate,) = lower(FIXTURES / "fp32", [GEMMINI], plan, check_level="each", keep_stages=True)
    (applied,) = candidate.record["transforms"]
    assert applied["status"] == "declined"
    assert applied["net_operations"] == 0 and reason in applied["reason"]
    assert baseline.text == candidate.text
    assert candidate.stages["transform-01-layout.propagate"] == candidate.stages["normalized"]


def test_a_plan_that_names_no_transforms_runs_layout_propagate():
    assert [row["pass"] for row in load_plan(None)["transforms"]] == ["layout.propagate"]
    assert load_plan({"schema": "merlin.plan", "transforms": []})["transforms"] == []
    (result,) = lower(FIXTURES / "attention-int8", [GEMMINI])
    (applied,) = result.record["transforms"]
    assert applied["pass"] == "layout.propagate" and applied["status"] == "applied"
    assert result.record["check"]["final"]["ok"]


def test_propagation_leaves_a_convolution_its_direct_schedule():
    prefer = {"units": ["gemmini"], "automatic": {"fusion": {"prefer": ["direct_convolution"]}}}
    plan = {"schema": "merlin.plan", "transforms": [{"pass": "layout.propagate"}], "placement": prefer}
    (result,) = lower(FIXTURES / "int8", [GEMMINI], plan)
    # The window transposes cancel against nothing, so they stay where discovery reads the convolution from.
    assert result.text.count('schedule = "direct_convolution"') == 1
    assert result.record["check"]["final"]["ok"]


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
    with pytest.raises(PlacementError, match="not a legal alternative"):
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
        subprocess.run([str(mlir_opt.path), "--allow-unregistered-dialect", str(directory / "interface.mlir"),
                        "-o", str(tmp_path / "roundtrip.mlir")], check=True)


def _replace_once(text, old, new):
    assert old in text
    return text.replace(old, new, 1)


def test_the_verifier_refuses_what_the_interface_does_not_allow():
    (result,) = lower(FIXTURES / "int8", [GEMMINI], check_level="none")
    text = result.text
    broken = {
        "program": _replace_once(text, 'merlin_iface.program = "forward", ', ''),
        "unit": _replace_once(text, 'unit = "gemmini"', 'unit = "tpu"'),
        "epilogue": _replace_once(text, "epilogue = []", 'epilogue = ["scale"]'),
    }
    for bad in broken.values():
        with pytest.raises(InterfaceError):
            verify(ir.parse(bad))


def test_the_independent_semantics_round_half_to_even_and_wrap():
    acc = np.array([[1, 3, -1, -300, 2**31 - 1]], np.int32)
    assert commit(acc, ["scale"], 0.5).tolist() == [[0, 2, 0, -128, 127]]  # 0.5 -> 0, 1.5 -> 2, -0.5 -> -0
    assert commit(acc, ["relu"], None).tolist() == [[1, 3, 0, 0, 2**31 - 1]]
    assert commit(acc, ["relu", "scale"], 0.5).tolist() == [[0, 2, 0, 0, 127]]
    lhs, rhs = np.full((1, 2), 127, np.int8), np.full((2, 1), 127, np.int8)
    assert matmul(lhs, rhs, np.array([2**31 - 1], np.int32)).tolist() == [[2**31 - 1 + 2 * 127 * 127 - 2**32]]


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
