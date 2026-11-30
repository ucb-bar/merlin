"""Each shared design's schedule machine, cross-checked against the RTL facts of its elaboration.

Runs only when a `merlin circt extract` directory is given: MERLIN_GEMMINI_FACTS (GemminiRocketConfig),
MERLIN_ATLAS_FACTS (atlas-npu AtlasCore) and MERLIN_GEMMINI_MX_FACTS (MxGemminiRocketConfig). Commands
are joined through each design's cca.json.
"""

import os
from pathlib import Path

import pytest

from merlin.compiler.schedule import from_design, geometry_from_machine
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"


def machine(design, env):
    facts = os.environ.get(env)
    if not facts:
        pytest.skip(f"set {env}")
    return from_design(load_design(DESIGNS / design / "spec"), Path(facts), DESIGNS / design / "cca.json")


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
    assert not m.unknowns


def test_gemmini_mx_accumulator_rows_are_words_of_two_memories_and_one_command_is_disabled():
    m = machine("mx_gemmini", "MERLIN_GEMMINI_MX_FACTS")
    scratchpad, accumulator = m.memory("scratchpad"), m.memory("accumulator")
    assert (scratchpad.banks, scratchpad.rows_per_bank) == (4, 4096)
    # AsymmetricTwoPortSyncMem writes both 512-bit memories at one address: a 128-byte row each word,
    # and the undeclared partition is the two accumulator instances of 256 rows
    assert (accumulator.banks, accumulator.rows_per_bank, accumulator.row_bytes) == (2, 256, 128)
    assert m.provenance["memory.accumulator.banks"] == (
        "rtl:storage.AsymmetricTwoPortSyncMem.banks (2 instance(s) x 1 bank(s) x 256 x 1024 bits, "
        "each word 2 memories side by side)")
    assert m.provenance["memory.accumulator.row_bits"].startswith("1024 = ")
    # the design marks MX_READ_SMEM disabled: no module of this elaboration decodes funct 28
    assert [i for i in m.decoded if not m.decodes(i)] == ["MX_READ_SMEM"]
    # the weight-stationary mesh is 16 x 16 PEs of 2 x 2 multipliers: no two-dimensional array fact to compare
    assert m.array_edge == 16 and m.provenance["array_edge.rtl"].startswith("no square two-dimensional RTL compute array")
    assert not m.unknowns
