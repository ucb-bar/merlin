"""Isolated RV32 LSU, L1 and global barrier probes with one shared backing word."""

import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.lane_memory import NoMemoryOrder
from merlin.testgen.qualification.warp_fences import qualify_fences
from merlin.testgen.qualification.warp_visibility import qualify_visibility
from merlin.verification.visibility import Visibility
from merlin.verification.warp_block import WarpBlock
from tests.integration.contracts.chisel import template

BENCH = Path(__file__).resolve().parent / "memory_reference"
DESIGN = Path("examples/designs/vortex")


@pytest.fixture(scope="module")
def variants():
    design = load_design(DESIGN / "spec")
    return qualify_visibility(design, qualify_fences(design))["global"]["variants"]


@pytest.fixture(scope="module")
def trace(tmp_path_factory, variants):
    if "MERLIN_TEST_VORTEX_MEMORY" not in os.environ:
        pytest.skip("set MERLIN_TEST_VORTEX_MEMORY to the private-cache probe source tree")
    root = Path(os.environ["MERLIN_TEST_VORTEX_MEMORY"])
    work = tmp_path_factory.mktemp("private_caches")
    manifest = json.loads((DESIGN / "provenance/sources.json").read_text())
    pin = manifest["reference_replay"]["two_private_caches"]
    assert pin["revision"] == manifest["sources"]["vortex"]["revision"]
    sources = {}
    for path, digest in pin["sha256"].items():
        data = (root / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, path
        local = work / "src" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        if local.stem in {"VX_core", "VX_mem_unit", "VX_socket", "VX_decode", "decode"}:
            sources[local.stem] = data.decode()
    sources["VX_core"] = sources["VX_core"].replace("lsu_lmem_if", "lmem_if")
    sources["VX_socket"] = sources["VX_socket"].replace("dcache_link_bus_if", "dc")
    for file in ("visibility.sv", "visibility.cpp"):
        (work / file).write_text(template(BENCH / (file + ".in"), sources))
    pair, = (v for v in variants if v["release"] and v["acquire"])
    subprocess.run(["bash", BENCH / "visibility.sh", pair["release"], pair["acquire"]],
                   cwd=work, check=True, timeout=240)
    return (work / "results.txt").read_text().splitlines()


def test_simx_and_rtl_masks(trace):
    block = WarpBlock(load_design(DESIGN / "spec"), [1])
    port, = block.fences
    counts = Counter()
    for mask, line in enumerate(trace[:256]):
        tag, code, flag = line.split()
        word = int(code, 16)
        assert tag == "decode" and word == mask << 20 | 0x0F
        counts[int(flag)] += 1
        if int(flag) == 8:
            with pytest.raises(NoMemoryOrder):
                block.issue(0, word, 4 * mask)
            continue
        request = block.issue(0, word, 4 * mask)
        batch = port.start(0, empty={})
        assert int(flag) == 2 * bool(batch.spaces) + bool(batch.acquire)
        assert set(batch.spaces + batch.acquire) == {"global"}
        port.complete(batch)
        assert request == port.retire(0)
    assert counts == {1: 16, 2: 28, 3: 196, 8: 16}
    block.finish()


def cases(trace):
    for line in trace:
        if line.startswith("writer="):
            yield {key: int(value, 16 if key in {"writer", "reader", "read", "backing"} else 10)
                   for key, value in (item.split("=") for item in line.split())}


def test_private_cache_stale_read_controls(trace):
    rows = list(cases(trace))
    assert len(rows) == 34
    assert Counter(r["fences"] for r in rows[:16] if r["read"] == 0x1234BEEF) == {0: 1, 1: 2, 2: 2, 3: 4}
    for row in rows:
        assert row["elig"] < row["unlock"]
        assert row["write"] == -1 or row["elig"] < row["write"] < row["unlock"]
        assert row["backing"] == (0xDEAD0102 if row["write"] == -1 else 0x1234BEEF)
        assert row["read"] == (0xDEAD0102 if row["warm"] and not row["fences"] & 2 else row["backing"])
    assert [r["writer"] for r in rows[-2:]] == [0x0FF0000F, 0x0330000F]
    assert all(r["writer"] == r["reader"] and r["read"] == 0x1234BEEF for r in rows[-2:])


def test_generated_words_match_all_visibility_predictions(trace, variants):
    predicted = {(v["release"], v["acquire"], t["warm"], t["delayed"]): t["read"]
                 for v in variants for t in v["trials"]}
    actual = {(hex(r["writer"]) if r["fences"] & 1 else None, hex(r["reader"]) if r["fences"] & 2 else None,
               bool(r["warm"]), bool(r["lag"])): int(r["read"] == 0x1234BEEF)
              for r in list(cases(trace))[16:32]}
    assert len(predicted) == 16 and predicted == actual


def test_private_view_matches_each_backing_and_read(trace):
    design = load_design(DESIGN / "spec")
    address = 0x9000 * 4
    for row in cases(trace):
        # Independent local profiles. Both barriers have unlocked in the RTL
        # before the final load. No cluster instructions are inferred here.
        memory = Visibility("global")
        producer, consumer = (WarpBlock(design, [1], visibility=memory) for _ in range(2))
        for core in (producer, consumer):
            cpu = core.warps[0].cpu
            cpu.registers["scalar_register", 1] = (address,) * cpu.warp.width
            cpu.registers["scalar_register", 2] = (0x1234BEEF,) * cpu.warp.width
        keys = [("global", address + i) for i in range(4)]
        memory.data.update(zip(keys, (0xDEAD0102).to_bytes(4, "little"), strict=True))
        load, store = 0x0000A183, 0x0020A023  # lw x3,0(x1) and sw x2,0(x1)
        if row["warm"]:
            assert consumer.issue(0, load, 0)[0].value == 0xDEAD0102
        producer.issue(0, store, 0)
        view, = producer.views
        post, = view.pending
        if row["write"] != -1:
            view.publish(post)
        for bit, core, key in [(1, producer, "writer"), (2, consumer, "reader")]:
            if row["fences"] & bit:
                core.issue(0, row[key], 4)
                port, = core.fences
                port.complete(port.start(0, empty={}))
                port.retire(0)
        assert int.from_bytes(bytes(memory.data[k] for k in keys), "little") == row["backing"]
        assert consumer.issue(0, load, 8)[0].value == row["read"]
        if view.pending:
            view.publish(post)
        producer.finish()
        consumer.finish()
