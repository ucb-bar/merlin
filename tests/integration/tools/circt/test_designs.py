"""RTL facts of the real Gemmini and Atlas elaborations.

Runs only when the elaborated FIRRTL and source roots are given:
MERLIN_GEMMINI_FIR, MERLIN_GEMMINI_SOURCE_ROOT, MERLIN_ATLAS_FIR, MERLIN_ATLAS_SOURCE_ROOT, plus
MERLIN_FIRTOOL and MERLIN_CIRCT_OPT. Expected values are the designs' Chisel parameters
(Gemmini GemminiConfigs defaults; Atlas VmemParams, MxuParams, VpuParams) and ISA sources.
"""

import os
from pathlib import Path

import pytest

from merlin.tools.circt import api


def _design(name: str, top: str, command: str, tmp_path_factory):
    fir, root = os.environ.get(f"MERLIN_{name}_FIR"), os.environ.get(f"MERLIN_{name}_SOURCE_ROOT")
    if not fir or not root:
        pytest.skip(f"set MERLIN_{name}_FIR and MERLIN_{name}_SOURCE_ROOT")
    out = tmp_path_factory.mktemp(name.lower())
    return api.extract(top=top, out=out, source_root=Path(root), fir=Path(fir), commands=[command])


@pytest.fixture(scope="module")
def gemmini(tmp_path_factory):
    return _design("GEMMINI", "Gemmini", "Gemmini:io_cmd_bits_*", tmp_path_factory)


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    return _design("ATLAS", "AtlasCore", "AtlasCore/scalar/decoder:io_instr", tmp_path_factory)


def _names(facts, fact_id):
    """Names of values compared over the whole field."""
    return {e["value"]: e["name"] for e in facts.get(fact_id).value["entries"]
            if e["compare"] == "==" and "?" not in e["pattern"]}


def test_gemmini_funct_catalog_matches_isa(gemmini):
    names = _names(gemmini, "command.io_cmd_bits_inst_funct")
    assert set(range(25)) | {126} <= set(names)
    assert (names[0], names[2], names[6], names[8], names[24], names[126]) == (
        "CONFIG_CMD", "LOAD_CMD", "PRELOAD_CMD", "LOOP_WS", "LOOP_WS_CONFIG_SPAD_AB", "COUNTER_OP")
    bounds = [e["name"] for e in gemmini.get("command.io_cmd_bits_inst_funct").value["entries"] if e["compare"] != "=="]
    assert "<= LOOP_WS_CONFIG_SPAD_C" in bounds
    accepted = {a["value"]: a["name"] for a in gemmini.get("command.io_cmd_bits_inst_funct").value["accepted"]}
    assert set(accepted) == set(range(26)) | {126}  # the donor's legal_funct 0..25, plus COUNTER_OP
    assert accepted[25] == "LOOP_WS_CONFIG_SPAD_C"


def test_gemmini_storage_and_mesh(gemmini):
    spad, acc = gemmini.get("storage.ScratchpadBank.mem").value, gemmini.get("storage.TwoPortSyncMem.mem").value
    assert (spad["instances"], spad["depth"], spad["width"], spad["total_bytes"]) == (4, 4096, 128, 256 * 1024)
    assert (acc["instances"], acc["total_bytes"]) == (2, 64 * 1024)
    mesh = next(f.value for f in gemmini.of_kind("compute") if f.value["unit"] == "MacUnit")
    assert (mesh["count"], mesh["shape"]) == (256, [16, 16])
    assert {p["name"]: p["width"] for p in mesh["unit_ports"]}["io_in_a"] == 8


def test_gemmini_operands_cover_mvin_rows(gemmini):
    rows = gemmini.get("operand.io_cmd_bits_rs2.52_48").value
    assert {"Scratchpad", "LoadController"} & {u["module"] for u in rows["uses"]}


def test_atlas_instruction_catalog_names_bitpats(atlas):
    entries = atlas.get("command.io_instr").value["entries"]
    named = {e["name"] for e in entries}
    assert {"ADD", "ADDI", "LW", "SW", "VMATMUL_MXU0", "VMATMUL_MXU1", "DMA_LOAD_ANY", "DMA_STORE_ANY",
            "VEXP", "VLOAD", "VSTORE", "CSR_STATUS"} <= named
    add = next(e for e in entries if e["name"] == "ADD")
    assert add["pattern"] == "b0000000??????????000?????0110011"


def test_atlas_storage_and_arrays(atlas):
    vmem = atlas.get("storage.Vmem.banks").value
    assert (vmem["banks"], vmem["total_bytes"]) == (6, 0x180000)
    arrays = {f.value["container"]: f.value for f in atlas.of_kind("compute")}
    assert arrays["AtlasCore/mxu0/core/peMesh"]["shape"] == [32, 32]
    assert arrays["AtlasCore/mxu1/core"]["count"] == 1024
    assert arrays["AtlasCore/vpu/core/mul"]["count"] == 16
