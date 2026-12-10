"""RTL facts of the real Gemmini, Gemmini-MX and Atlas elaborations.

Runs only when the elaborated FIRRTL and source roots are given:
MERLIN_GEMMINI_FIR, MERLIN_GEMMINI_SOURCE_ROOT, MERLIN_GEMMINI_MX_FIR, MERLIN_GEMMINI_MX_SOURCE_ROOT,
MERLIN_ATLAS_FIR, MERLIN_ATLAS_SOURCE_ROOT, plus MERLIN_FIRTOOL and MERLIN_CIRCT_OPT. Expected values
are the designs' Chisel parameters (Gemmini GemminiConfigs defaults; Gemmini-MX standaloneMxFPConfig
and GemminiScalingFactorMemConfig; Atlas VmemParams, MxuParams, VpuParams), their ISA sources, and
the instruction encodings of the public design descriptions in examples/designs/*/spec.
"""

import os
from pathlib import Path

import pytest

from merlin.contracts.io import load_design
from merlin.tools.circt import api

SPECS = Path(__file__).parents[4] / "examples/designs"


def _design(name: str, top: str, command: str, tmp_path_factory, *, packed_inputs=()):
    fir, root = os.environ.get(f"MERLIN_{name}_FIR"), os.environ.get(f"MERLIN_{name}_SOURCE_ROOT")
    if not fir or not root:
        pytest.skip(f"set MERLIN_{name}_FIR and MERLIN_{name}_SOURCE_ROOT")
    out = tmp_path_factory.mktemp(name.lower())
    return api.extract(top=top, out=out, source_root=Path(root), fir=Path(fir), commands=[command],
                       packed_inputs=packed_inputs)


@pytest.fixture(scope="module")
def gemmini(tmp_path_factory):
    return _design("GEMMINI", "Gemmini", "Gemmini:io_cmd_bits_*", tmp_path_factory)


@pytest.fixture(scope="module")
def gemmini_mx(tmp_path_factory):
    return _design("GEMMINI_MX", "Gemmini", "Gemmini:io_cmd_bits_*", tmp_path_factory,
                   packed_inputs=["Gemmini/mx_requantizer/quantLut:io_lut_write_*"])


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    return _design("ATLAS", "AtlasCore", "AtlasCore/scalar/decoder:io_instr", tmp_path_factory)


def _spec_functs(design: str) -> dict[int, str]:
    """RoCC funct -> instruction id declared by the design description (custom-3 words only)."""
    instructions = load_design(SPECS / design / "spec").isa["instructions"]
    assert all(i["match"] & 0x7F == 0x7B for i in instructions)
    return {i["match"] >> 25: i["id"] for i in instructions}


def _accepted(facts) -> dict[int, str]:
    return {a["value"]: a["name"] for a in facts.get("command.io_cmd_bits_inst_funct").value["accepted"]}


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


def test_gemmini_accepts_exactly_the_described_functs(gemmini):
    assert set(_accepted(gemmini)) == set(_spec_functs("gemmini"))


def test_gemmini_mx_funct_catalog(gemmini_mx):
    accepted = _accepted(gemmini_mx)
    assert set(accepted) == set(range(28)) | set(range(29, 40)) | {125, 126}
    assert (accepted[27], accepted[33], accepted[34], accepted[39], accepted[125]) == (
        "MX_LOAD_SCALES", "VPU_EXEC", "SPAD_REQUANT", "LOOP_WS_CONFIG_KMIX_A", "QUEUE_FREE")


def test_gemmini_mx_rtl_never_decodes_mx_read_smem(gemmini_mx):
    """GemminiISA.scala declares MX_READ_SMEM = 28 and the description lists it, but no module reads it."""
    described = _spec_functs("mx_gemmini")
    assert described[28] == "MX_READ_SMEM"
    assert set(described) - set(_accepted(gemmini_mx)) == {28}
    assert set(_accepted(gemmini_mx)) <= set(described)


def test_gemmini_mx_storage_and_mesh(gemmini_mx):
    spad = gemmini_mx.get("storage.ScratchpadBank.mem").value
    assert (spad["instances"], spad["total_bytes"]) == (4, 256 * 1024)
    acc = gemmini_mx.get("storage.AsymmetricTwoPortSyncMem.banks").value
    assert acc["total_bytes"] == 64 * 1024
    # SyncMem.scala writes both chunk memories of one accumulator at io.waddr: a 1024-bit word, 256 deep
    assert (acc["instances"], acc["banks"], acc["slices"], acc["depth"], acc["width"]) == (2, 1, 2, 256, 1024)
    scales = gemmini_mx.get("storage.ScalingFactorMem.subs").value
    assert (scales["banks"], scales["total_bytes"]) == (8, 16 * 1024)
    # 16 x 16 PEs of 2 x 2 multipliers; a configuration with the VPU adds its own compute fact
    mesh = gemmini_mx.get("compute.Multiplier2x2.Gemmini.ex_controller.mesh.mesh").value
    assert (mesh["unit"], mesh["count"], mesh["shape"]) == ("Multiplier2x2", 1024, [16, 16, 2, 2])


def test_gemmini_mx_lut_record_layout(gemmini_mx):
    records = {fact.value["ports"]: fact for fact in gemmini_mx.of_kind("packed_record")}
    assert set(records) == {f"io_lut_write_{side}_bits_data" for side in ("act_in", "act_out", "weight")}
    for fact in records.values():
        assert fact.value["module"] == "QuantLut"
        assert (fact.value["records"], fact.value["record_bits"]) == (64, 96)
        assert (fact.value["entries_per_record"], fact.value["entry_bits"]) == (16, 6)
        assert fact.value["offsets"] == list(range(0, 96, 6))
        assert all("QuantLut.scala" in str(evidence.rtl[0]) for evidence in fact.evidence[:-1])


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


def test_atlas_decodes_every_described_encoding(atlas):
    patterns = set()
    for e in atlas.get("command.io_instr").value["entries"]:
        bits = e["pattern"][1:]
        mask = int("".join("0" if c == "?" else "1" for c in bits), 2)
        match = int("".join("0" if c == "?" else c for c in bits), 2)
        if e["compare"] == "==" and "ScalarDecoder" in e["decoded_in"]:
            patterns.add((mask, match))
    described = {(i["mask"], i["match"]) for i in load_design(SPECS / "atlas" / "spec").isa["instructions"]}
    assert described <= patterns
