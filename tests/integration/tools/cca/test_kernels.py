"""Commands lifted from real Gemmini and Atlas programs.

Runs only when the inputs are given: MERLIN_GEMMINI_FACTS (a `merlin circt extract` directory) with
MERLIN_GEMMINI_ELF (gemmini-rocc-tests matmul_ws-baremetal), and MERLIN_ATLAS_FACTS with
MERLIN_ATLAS_WORDS and MERLIN_ATLAS_SOURCE (atlas-mlir test/examples/mxu0_k2, assembled with the
atlas-npu baremetal assembler). Expected values are the programs' own sources. MERLIN_GEMMINI_MX_FACTS
(the MxGemminiRocketConfig extraction) checks only the MX target, since no MX program exists here.
"""

import os
from pathlib import Path

import pytest

from merlin.tools.cca import api
from merlin.tools.cca.lifting import load_target

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def _env(*names):
    values = [os.environ.get(n) for n in names]
    if not all(values):
        pytest.skip("set " + ", ".join(names))
    return [Path(v) for v in values]


@pytest.mark.parametrize("design, env, missing", [
    ("gemmini", "MERLIN_GEMMINI_FACTS", []),
    ("atlas", "MERLIN_ATLAS_FACTS", []),
    ("mx_gemmini", "MERLIN_GEMMINI_MX_FACTS", ["MX_READ_SMEM"]),  # described, never decoded by the RTL
])
def test_every_decoded_command_joins_its_description_and_has_a_role(design, env, missing):
    (facts,) = _env(env)
    target = load_target(DESIGNS / design / "cca.json", facts)
    assert target.spec["described_not_decoded"] == missing
    assert target.spec["decoded_not_described"] == []
    if design != "atlas":  # Atlas scalar instructions run on the scalar machine and need no role
        assert {p.name for p in target.patterns} == set(target.roles)


def test_gemmini_matmul_ws_commands_match_the_test_source(tmp_path):
    facts, elf = _env("MERLIN_GEMMINI_FACTS", "MERLIN_GEMMINI_ELF")
    lifted = api.lift(target=DESIGNS / "gemmini" / "cca.json", facts=facts, out=tmp_path, elf=elf)
    names = [e["name"] for e in lifted["events"]]
    assert names[:3] == ["FLUSH_CMD", "CONFIG_CMD", "LOAD_CMD"]  # gemmini_flush, gemmini_config_ld, mvin A
    config = lifted["events"][1]  # CONFIG_LD with stride DIM * sizeof(elem_t), the spec's "load" payload
    assert config["form"] == "load" and config["fields"]["load.host_stride_bytes"] == 16
    loads = [e for e in lifted["events"] if e["name"] == "LOAD_CMD"][:4]
    assert [e["fields"]["destination_row"] for e in loads] == [0, 16, 32, 48]  # A_addr + n*DIM
    assert all((e["fields"]["destination_columns"], e["fields"]["destination_rows"]) == (16, 16) for e in loads)
    assert lifted["commands"]["LOAD_CMD"]["described_as"] == "MVIN"
    assert lifted["status"]["reason"] == "the program called exit"


def test_atlas_mxu0_k2_commands_match_the_assembly(tmp_path):
    facts, words, source = _env("MERLIN_ATLAS_FACTS", "MERLIN_ATLAS_WORDS", "MERLIN_ATLAS_SOURCE")
    lifted = api.lift(target=DESIGNS / "atlas" / "cca.json", facts=facts, out=tmp_path, words=words, source=source)
    assert lifted["status"]["reason"] == "ecall"
    first_load = next(e for e in lifted["events"] if e["name"] == "DMA_LOAD_ANY")
    # DMA.LOAD x6=0, x1=0x90000<<12, x2=1024, channel 0
    assert {k: o["value"] for k, o in first_load["operands"].items()} == {
        "local_address_register": 0, "host_address_register": 0x90000000, "size_register": 1024}
    assert first_load["fields"] == {"channel": 0}
    names = [e["name"] for e in lifted["events"]]
    assert {"VMATPUSH_W_MXU0", "VMATMUL_MXU0", "VMATMUL_ACC_MXU0", "VMATPOP_BF16_MXU0", "DMA_STORE_ANY"} <= set(names)
    roles = {s["name"]: s["role"] for s in lifted["sites"]}
    assert (roles["DMA_LOAD_ANY"], roles["VMATMUL_MXU0"], roles["DMA_WAIT_ANY"]) == ("load", "compute", "sync")


def _unknown_roots(lifted: dict) -> set[str]:
    """Why the values behind a stopping branch are unknown."""
    roots = set()
    for wid in lifted["status"].get("writes", []):
        w = lifted["writes"][str(wid)]
        if w["value"] is None and not w["sources"]:
            roots.add(w["note"])
    return roots


def test_every_atlas_program_runs_to_its_halt_or_to_data_the_emulator_cannot_know(tmp_path):
    """MERLIN_ATLAS_PROGRAMS: directories of `<name>.hex` files separated by ':' (assembled programs, and
    atlas-mlir kernels compiled with atlas-opt and atlas-emit); MERLIN_ATLAS_SOURCES: directories of
    `<name>.S` separated by ':' (atlas-npu baremetal/assembly and atlas-mlir test/examples)."""
    (facts,) = _env("MERLIN_ATLAS_FACTS")
    _env("MERLIN_ATLAS_PROGRAMS")
    programs = [Path(d) for d in os.environ["MERLIN_ATLAS_PROGRAMS"].split(":") if d]
    dirs = [Path(d) for d in os.environ.get("MERLIN_ATLAS_SOURCES", "").split(":") if d]
    hexes = sorted(h for d in programs for h in d.glob("*.hex"))
    assert hexes
    allowed = {"memory the program did not write", "control and status register"}
    for words in hexes:
        source = next((d / f"{words.stem}.S" for d in dirs if (d / f"{words.stem}.S").exists()), None)
        lifted = api.lift(target=DESIGNS / "atlas" / "cca.json", facts=facts, out=tmp_path / words.parent.name / words.stem,
                          words=words, source=source)
        reason = lifted["status"]["reason"]
        assert reason in ("ecall", "ebreak", "ran past the last instruction") or (reason.startswith("branch on an unknown value")
                                                and _unknown_roots(lifted) <= allowed), (words.stem, reason)
        assert all(s["role"] for s in lifted["sites"]), words.stem


def _gemmini_programs():
    programs = os.environ.get("MERLIN_GEMMINI_PROGRAMS")
    return sorted(Path(programs).glob("*-baremetal")) if programs else []


@pytest.mark.parametrize("elf", _gemmini_programs(), ids=lambda p: p.name)
def test_every_gemmini_baremetal_test_lifts_to_its_end_or_to_accelerator_results(elf, tmp_path):
    """MERLIN_GEMMINI_PROGRAMS: gemmini-rocc-tests build/bareMetalC. The runtime calls main(0, 0).
    MERLIN_CCA_BUDGET bounds the scalar instructions per program (default one billion)."""
    (facts,) = _env("MERLIN_GEMMINI_FACTS")
    allowed = {"memory the program did not write", "accelerator response"}
    budget = int(os.environ.get("MERLIN_CCA_BUDGET", 1_000_000_000))
    lifted = api.lift(target=DESIGNS / "gemmini" / "cca.json", facts=facts, out=tmp_path, elf=elf,
                      registers={"a0": 0, "a1": 0}, budget=budget, max_events=100)
    reason = lifted["status"]["reason"]
    ended = reason in ("returned from the entry", "the program called exit")
    assert ended or (reason.startswith("branch on an unknown value") and _unknown_roots(lifted) <= allowed), \
        (reason, _unknown_roots(lifted))
    assert all(s["role"] for s in lifted["sites"])
