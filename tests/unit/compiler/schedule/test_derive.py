"""A machine and block geometry from each shared design description, and their refusals."""

from pathlib import Path

import pytest

from merlin.compiler.schedule import BlockScheduleError, from_design, geometry_from_machine
from merlin.compiler.schedule.kernel_ir.machine import GeometryDisagreement
from merlin.contracts import load_design
from merlin.tools.circt.facts import Fact, FactSet

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def machine(name, facts=None):
    return from_design(load_design(DESIGNS / name / "spec"), facts)


def test_row_addressed_stationary_design_projects_to_a_block_geometry():
    m = machine("gemmini")
    assert (m.hazard_resolution, m.array_edge) == ("interlocked", 16)
    assert {(x.name, x.rows, x.banks, x.accumulates) for x in m.memories} == {
        ("scratchpad", 16384, 4, False), ("accumulator", 1024, 2, True)}
    g = geometry_from_machine(m)
    assert (g.block, g.operand_rows, g.operand_bank_rows, g.accumulator_rows, g.separate_accumulator_space) == (
        16, 16384, 4096, 1024, True)
    assert not m.unknowns


def test_design_without_an_accumulator_store_is_refused_by_the_block_schedule():
    m = machine("atlas")
    assert m.hazard_resolution == "explicit"
    assert [s.instr for s in m.syncs] == ["DELAY", "DMA_WAIT_ANY"]
    with pytest.raises(BlockScheduleError, match="no addressable accumulator"):
        geometry_from_machine(m)


def test_undeclared_compute_organization_and_banks_stay_unknown():
    m = machine("mx_gemmini")
    assert m.array_edge is None
    assert {(u.quantity, u.where) for u in m.unknowns} == {("memory.banks", "accumulator"), ("unit.kind", "compute")}
    with pytest.raises(BlockScheduleError, match="no square array edge"):
        geometry_from_machine(m)


def facts(*items):
    return FactSet("test", "Top", {}, [Fact(i, k, "", v) for i, k, v in items])


def test_rtl_facts_confirm_or_contradict_the_declared_geometry():
    store = {"banks": 4, "instances": 1, "total_bytes": 262144}
    agreeing = machine("gemmini", facts(("storage.sp", "storage", store), ("compute.mesh", "compute", {"shape": [16, 16]})))
    assert agreeing.provenance["memory.scratchpad"] == "rtl:storage.sp"
    assert agreeing.provenance["array_edge.rtl"] == "compute.mesh"
    with pytest.raises(GeometryDisagreement, match="8x8"):
        machine("gemmini", facts(("compute.mesh", "compute", {"shape": [8, 8]})))
