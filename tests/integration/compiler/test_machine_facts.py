"""Each shared design's schedule machine, cross-checked against the RTL facts of its elaboration.

Runs only when a `merlin circt extract` directory is given: MERLIN_GEMMINI_FACTS (GemminiRocketConfig),
MERLIN_ATLAS_FACTS (atlas-npu AtlasCore) and MERLIN_GEMMINI_MX_FACTS (MxGemminiRocketConfig). Commands
are joined through each design's ISA and RTL binding.
"""

import importlib.util
import os
from pathlib import Path

import pytest

from merlin.compiler.schedule import from_design, geometry_from_machine
from merlin.contracts import load_design
from merlin.contracts.hardware.facts import derive
from merlin.tools.cca.lifting import load_target
from merlin.tools.circt.coverage import rtl_coverage
from merlin.tools.circt.facts import FactSet

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"


def machine(design, env):
    facts = os.environ.get(env)
    if not facts:
        pytest.skip(f"set {env}")
    return from_design(load_design(DESIGNS / design / "spec"), Path(facts), DESIGNS / design / "spec")


def test_gemmini_storage_mesh_and_commands_agree_with_its_rtl():
    m = machine("gemmini", "MERLIN_GEMMINI_FACTS")
    scratchpad, accumulator = m.memory("scratchpad"), m.memory("accumulator")
    assert (scratchpad.banks, scratchpad.rows_per_bank, scratchpad.nbytes) == (4, 4096, 256 * 1024)
    assert (accumulator.banks, accumulator.rows_per_bank, accumulator.nbytes) == (2, 512, 64 * 1024)
    assert m.provenance["memory.scratchpad.banks"].endswith("rtl:storage.ScratchpadBank.mem (4 instance(s) x 1 bank(s) x 4096 x 128 bits)")
    assert m.provenance["memory.accumulator.row_bits"].startswith("512 = ")
    assert m.array_edge == 16 and m.provenance["array_edge.rtl"] == "compute.MacUnit.Gemmini.ex_controller.mesh.mesh"
    assert all(m.decodes(i) for i in m.decoded) and m.decoded["MVIN"] == "LOAD_CMD"
    assert not m.unknowns
    assert geometry_from_machine(m).operand_bank_rows == 4096


def test_atlas_vector_memory_arrays_and_commands_agree_with_its_rtl():
    m = machine("atlas", "MERLIN_ATLAS_FACTS")
    vmem = m.memory("vmem")
    assert (vmem.banks, vmem.rows_per_bank, vmem.row_bytes) == (6, 8192, 32)
    assert m.provenance["memory.vmem.row_bits"].startswith("256 = ")
    assert m.array_edge == 32
    assert m.provenance["array_edge.rtl"] == ("compute.E4M3Mul.AtlasCore.mxu0.core.peMesh,"
                                              "compute.E4M3Mul.AtlasCore.mxu1.core")
    assert all(m.decodes(i) for i in m.decoded) and len(m.decoded) == 99
    assert {s.instr for s in m.syncs if s.orders == "completion"} == {"DMA_WAIT_ANY"}
    assert not m.unknowns


def test_gemmini_mx_accumulator_rows_are_words_of_two_memories_and_one_command_is_disabled():
    m = machine("mx_gemmini", "MERLIN_GEMMINI_MX_FACTS")
    scratchpad, accumulator = m.memory("scratchpad"), m.memory("accumulator")
    assert (scratchpad.banks, scratchpad.rows_per_bank) == (4, 4096)
    # AsymmetricTwoPortSyncMem writes both 512-bit memories at one address: a 128-byte row each word,
    # and the declared partition agrees with the two accumulator instances of 256 rows
    assert (accumulator.banks, accumulator.rows_per_bank, accumulator.row_bytes) == (2, 256, 128)
    assert m.provenance["memory.accumulator.banks"] == (
        "software.memories.accumulator.banks = rtl:storage.AsymmetricTwoPortSyncMem.banks "
        "(2 instance(s) x 1 bank(s) x 256 x 1024 bits, "
        "each word 2 memories side by side)")
    assert m.provenance["memory.accumulator.row_bits"].startswith("1024 = ")
    # the design marks MX_READ_SMEM disabled: no module of this elaboration decodes funct 28
    assert [i for i in m.decoded if not m.decodes(i)] == ["MX_READ_SMEM"]
    # the weight-stationary mesh is 16 x 16 PEs of 2 x 2 multipliers: no two-dimensional array fact to compare
    assert m.array_edge == 16 and m.provenance["array_edge.rtl"].startswith("no square two-dimensional RTL compute array")
    assert not m.unknowns
    assert "rtl:storage.ScalingFactorMem.subs" in m.provenance["storage_resources.scale_memory.banks"]
    assert not any(memory.name == "scale_memory" for memory in m.memories)
    assert geometry_from_machine(m).operand_rows == 16384


@pytest.mark.parametrize("target, env, memory, fact_id", [
    ("gemmini", "MERLIN_GEMMINI_FACTS", "scratchpad", "storage.ScratchpadBank.mem"),
    ("mx_gemmini", "MERLIN_GEMMINI_MX_FACTS", "scratchpad", "storage.ScratchpadBank.mem"),
    ("atlas", "MERLIN_ATLAS_FACTS", "vmem", "storage.Vmem.banks"),
])
def test_experiment_prep_inventory_keeps_rtl_evidence_and_rejects_wrong_banks(target, env, memory, fact_id):
    facts_dir = os.environ.get(env)
    if not facts_dir:
        pytest.skip(f"set {env}")
    helper = DESIGNS.parent / "tutorials/support/experiment_prep/rtl_controls.py"
    module = importlib.util.spec_from_file_location("rtl_controls", helper)
    prep = importlib.util.module_from_spec(module)
    module.loader.exec_module(prep)

    design_dir = DESIGNS / target
    design = load_design(design_dir / "spec")
    rtl = FactSet.read(Path(facts_dir) / "facts.json")
    binding = load_target(design_dir / "spec", rtl)
    selected = from_design(design, rtl, binding)
    report = rtl_coverage(design, rtl, binding, selected, derive(design, rtl))
    assert report["spec_sha256"] == design.sha256
    assert set(report["isa"]["decoded"]) == {name for name in selected.decoded if selected.decodes(name)}
    row = next(item for item in report["observations"] if item["fact"] == fact_id)
    assert row["spec"]["path"] == f"sw.memories.{memory}"
    assert row["source_resolved"] == rtl.get(fact_id).value["authored"]
    assert fact_id in row["spec"]["binding"]
    assert row["value"]["ports_per_bank"] and row["locations"]
    assert row["promotion_checks"]

    negative = prep.bank_mismatch_example(design, rtl, memory, fact_id)
    assert negative["declared_banks"] == selected.memory(memory).banks == negative["observed_banks"]
    assert negative["negative_control_banks"] == negative["declared_banks"] * 2
    assert negative["preserved_capacity_bytes"] == row["value"]["total_bytes"]
    assert rtl.get(fact_id).value["banks"] == row["value"]["banks"]
    if target == "mx_gemmini":
        scale = next(item for item in report["observations"] if item["fact"] == "storage.ScalingFactorMem.subs")
        assert scale["comparison"] == "physical_storage_checked"
        assert scale["spec"] == {
            "path": "sw.storage_resources.scale_memory", "bytes": 16384, "banks": 8, "row_bytes": 16,
            "rows_per_bank": 128,
        }
        control = prep.storage_resource_mismatch(design, rtl, "scale_memory")
        assert control["preserved_capacity_bytes"] == 16384
        assert control["negative_control_banks"] == 16
        assert "storage.ScalingFactorMem.subs" in control["hardware_facts_diagnostic"]
        assert "storage.ScalingFactorMem.subs" in control["diagnostic"]
