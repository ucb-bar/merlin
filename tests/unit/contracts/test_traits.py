"""Architecture traits derived from the shared design descriptions."""

from copy import deepcopy
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.contracts import load_design
from merlin.contracts.authored import _load_bundled
from merlin.contracts.hardware.traits import TRAITS, derive

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"


@pytest.mark.parametrize("name, expected, unknown", [
    ("gemmini", {"systolic", "weight_stationary", "scratchpad", "accumulator", "banked", "explicit_dma", "rocc",
                 "queued_dependency", "hardware_hazards", "int8_int32acc"}, set()),
    ("atlas", {"systolic", "reduction_tree", "vector", "weight_stationary", "scratchpad", "register_file", "banked",
               "explicit_dma", "mmio_csr", "in_order", "software_hazards", "fp8", "bf16"}, set()),
    ("mx_gemmini", {"systolic", "weight_stationary", "scratchpad", "accumulator", "banked", "explicit_dma", "rocc",
                    "queued_dependency", "hardware_hazards", "fp8", "bf16", "block_scaled"}, set()),
])
def test_traits_follow_the_declarations(name, expected, unknown):
    traits = derive(load_design(DESIGNS / name / "spec"))
    assert traits.present == expected
    assert set(traits.unknown) == unknown
    assert set(traits.evidence) == expected


def test_atlas_units_come_from_their_own_declarations():
    traits = derive(load_design(DESIGNS / "atlas" / "spec"))
    # MXU0 rounds at every cell, MXU1 once per 32-element K step.
    assert traits.evidence["systolic"] == "software.dataflow.families.systolic.organization"
    assert traits.evidence["reduction_tree"] == "software.dataflow.families.tree.organization"
    assert traits.evidence["vector"] == "software.dataflow.families.vpu.family"
    # Its two accumulator slots per unit are named by an instruction field, not by a row address.
    assert traits.evidence["register_file"].startswith("software.mappings.mxu")
    assert "accumulator" not in traits.present


def test_the_mx_gemmini_vector_unit_needs_its_profile_binding():
    from tests.unit.contracts.test_mx_gemmini_spec import PROFILE, SPEC

    base = derive(load_design(SPEC))
    bound = derive(_load_bundled(SPEC, profile=deepcopy(PROFILE)))
    assert "vector" not in base.present
    assert bound.present == base.present | {"vector"}
    assert bound.evidence["vector"] == "software.elementwise_mappings.vpu_scalar.columns"


def test_systolic_follows_the_stationary_operand_not_the_instruction_name():
    design = deepcopy(load_design(DESIGNS / "mx_gemmini" / "spec"))
    del design.software["mappings"]["projection"]["retained_inputs"]
    traits = derive(design)
    assert not {"systolic", "weight_stationary"} & traits.present
    assert "projection" in traits.unknown["compute"]


def test_simt_needs_a_declared_warp_hierarchy():
    from merlin.compiler.schedule import from_design

    design = deepcopy(load_design(DESIGNS / "gemmini" / "spec"))
    programming = design.software["programming"]
    assert "simt" not in derive(design).present
    programming["hierarchy"] = [{"name": "core", "extent": 4}, {"name": "warp", "extent": 8},
                                {"name": "lane", "extent": 32}]
    traits = derive(design)
    assert "simt" in traits.present and traits.evidence["simt"] == "software.programming.hierarchy"
    machine = from_design(design)
    assert [(level.name, level.extent) for level in machine.hierarchy.levels] == [("core", 4), ("warp", 8), ("lane", 32)]
    programming["hierarchy"] = [{"name": "core", "extent": 4}, {"name": "lane", "extent": 32}]
    assert "simt" not in derive(design).present
    programming["hierarchy"] = [{"name": "warp", "extent": 8}, {"name": "lane", "extent": 1}]
    assert "simt" not in derive(design).present


def test_requirements_outside_the_vocabulary_are_errors():
    traits = derive(load_design(DESIGNS / "gemmini" / "spec"))
    assert traits.satisfies({"systolic", "accumulator"}) and not traits.satisfies({"simt"})
    assert traits.present <= TRAITS
    with raises(ValueError, contains="unknown trait"):
        traits.satisfies({"gemmini"})


@pytest.mark.parametrize("target,kind,expected,refused", [
    ("rvv", "vector", {"compute/vector", "compute/scalable-vector"}, {"compute/simt"}),
    ("muon", "simt", {"compute/simt"}, {"compute/scalable-vector"}),
    ("vortex", "simt", {"compute/simt"}, {"compute/vector"}),
    ("atlas", "systolic", {"compute/vector"}, {"compute/scalable-vector"}),
    ("vta", "unknown", {"communication/dma"}, {"compute/systolic", "compute/vector"}),
])
def test_guidance_and_machine_follow_typed_execution(target, kind, expected, refused):
    from merlin.compiler.schedule import from_design
    from merlin.library import select

    design = load_design(DESIGNS / target / "spec")
    selected = {guide.id for guide in select(derive(design))}
    assert expected <= selected and refused.isdisjoint(selected)
    assert from_design(design).units[0].kind == kind


def test_explicit_matrix_organization_overrides_stage_heuristics():
    from merlin.compiler.schedule import from_design

    design = load_design(DESIGNS / "gemmini/spec")
    design.software["dataflow"]["families"]["array"] = {
        "family": "matrix", "organization": "outer_product", "stationary": "out",
    }
    design.software["programming"]["hazard_policy"] = "no_hardware_interlock"
    traits = derive(design)
    assert {"outer_product", "output_stationary"} <= traits.present
    assert not {"systolic", "hardware_hazards", "weight_stationary"} & traits.present
    machine = from_design(design)
    assert machine.units[0].kind == "spatial"
    assert machine.hazard_resolution is machine.array_edge is None
