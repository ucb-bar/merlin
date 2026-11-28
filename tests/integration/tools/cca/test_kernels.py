"""Commands lifted from real Gemmini and Atlas programs.

Runs only when the inputs are given: MERLIN_GEMMINI_FACTS (a `merlin circt extract` directory) with
MERLIN_GEMMINI_ELF (gemmini-rocc-tests matmul_ws-baremetal), and MERLIN_ATLAS_FACTS with
MERLIN_ATLAS_WORDS and MERLIN_ATLAS_SOURCE (atlas-mlir test/examples/mxu0_k2, assembled with the
atlas-npu baremetal assembler). Expected values are the programs' own sources.
"""

import os
from pathlib import Path

import pytest

from merlin.tools.cca import api

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def _env(*names):
    values = [os.environ.get(n) for n in names]
    if not all(values):
        pytest.skip("set " + ", ".join(names))
    return [Path(v) for v in values]


def test_gemmini_matmul_ws_commands_match_the_test_source(tmp_path):
    facts, elf = _env("MERLIN_GEMMINI_FACTS", "MERLIN_GEMMINI_ELF")
    lifted = api.lift(target=DESIGNS / "gemmini" / "cca.json", facts=facts, out=tmp_path, elf=elf)
    names = [e["name"] for e in lifted["events"]]
    assert names[:3] == ["FLUSH_CMD", "CONFIG_CMD", "LOAD_CMD"]  # gemmini_flush, gemmini_config_ld, mvin A
    config = lifted["events"][1]
    assert config["fields"][0] == 1 and config["fields"][2] == 16  # CONFIG_LD with stride DIM * sizeof(elem_t)
    loads = [e for e in lifted["events"] if e["name"] == "LOAD_CMD"][:4]
    assert [e["fields"][1] for e in loads] == [0, 16, 32, 48]  # A_addr + n*DIM
    assert all(e["fields"][2:] == [16, 16] for e in loads)  # DIM x DIM tiles
    assert lifted["status"]["reason"] == "the program called exit"


def test_atlas_mxu0_k2_commands_match_the_assembly(tmp_path):
    facts, words, source = _env("MERLIN_ATLAS_FACTS", "MERLIN_ATLAS_WORDS", "MERLIN_ATLAS_SOURCE")
    lifted = api.lift(target=DESIGNS / "atlas" / "cca.json", facts=facts, out=tmp_path, words=words, source=source)
    assert lifted["status"]["reason"] == "ecall"
    first_load = next(e for e in lifted["events"] if e["name"] == "DMA_LOAD_ANY")
    assert first_load["fields"] == [0, 0, 0x90000000, 1024]  # DMA.LOAD x6=0, x1=0x90000<<12, x2=1024, channel 0
    names = [e["name"] for e in lifted["events"]]
    assert {"VMATPUSH_W_MXU0", "VMATMUL_MXU0", "VMATMUL_ACC_MXU0", "VMATPOP_BF16_MXU0", "DMA_STORE_ANY"} <= set(names)
    roles = {s["name"]: s["role"] for s in lifted["sites"]}
    assert (roles["DMA_LOAD_ANY"], roles["VMATMUL_MXU0"], roles["DMA_WAIT_ANY"]) == ("load", "compute", "sync")
