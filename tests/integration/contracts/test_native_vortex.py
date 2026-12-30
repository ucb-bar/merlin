"""Compare Vortex's declared lane accesses and arrival state against RTL/SimX."""

import json
import runpy
import subprocess
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode, encode
from merlin.verification.lane_registers import LaneRegisters
from merlin.verification.warp_block import WarpBlock
from merlin.verification.warp_control import WarpTrace
from merlin.verification.warp_memory import Access, WarpMemory
from tests.integration.contracts.test_native_streams import pinned

BENCH = Path(__file__).resolve().parent / "memory_reference"


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    source = pinned("MERLIN_TEST_VORTEX_SRC", "vortex")
    work = tmp_path_factory.mktemp("memory")
    subprocess.run(["bash", BENCH / "build.sh", source], cwd=work, check=True, timeout=120)
    result = runpy.run_path(str(BENCH / "generate.py"))["generate"](work / "obj_dir/Vtb")
    inputs = json.loads(Path("examples/designs/vortex/provenance/sources.json").read_text())
    assert result["revision"] == inputs["sources"]["vortex"]["revision"]
    return result


def image(case, key):
    spaces = {r["address"] & ~3: r["space"] for r in case["lanes"]}
    return {(spaces[addr], addr + i): b
            for addr, value in case[key] for i, b in enumerate(value.to_bytes(4, "little"))}


def test_native_comparison(oracle):
    design = load_design("examples/designs/vortex/spec")
    cpu = LaneRegisters(design)
    memory = WarpMemory(design)
    checked = 0
    for row in oracle["memory"]:
        warp = WarpTrace(cpu, row["mask"])
        for reg, key in enumerate(("x1", "x2", "x3_before"), 1):
            cpu.registers["scalar_register", reg] = tuple(row[key])
        if row["case"] == "consume":
            assert memory.data == image(row, "memory_before")
        else:
            memory.data = image(row, "memory_before")
        if row["status"] not in ("read", "write"):
            before = cpu.registers.copy(), memory.data.copy()
            errors = {"overlap": "conflicting stores", "illegal": "no instruction matches",
                      "address_only": "unsupported address in lane 1", "misaligned": "unaligned.*lane 2"}
            with pytest.raises(ValueError, match=errors[row["status"]]):
                memory.step(warp, row["word"])
            assert before == (cpu.registers, memory.data)
            continue
        assert decode(cpu.modes, row["word"])[0] == row["op"]
        expected = tuple(Access(r["tid"], r["space"], r["address"], r["size"], r["value"],
                                row["status"] == "write") for r in row["lanes"])
        assert memory.step(warp, row["word"]) == expected, row["case"]
        assert cpu.registers["scalar_register", 3] == tuple(row["x3_after"]), row["case"]
        assert memory.data == image(row, "memory_after"), row["case"]
        checked += len(expected)
    assert checked == 106


def test_blocking_arrivals(oracle):
    block = WarpBlock(load_design("examples/designs/vortex/spec"), [15] * 4)
    block.bind(1, 2, (0, 1))
    block.bind(0, 2, (2, 3))
    block.bind(1, 7, (0,))
    held = accepted = 0
    for row in oracle["barriers"]:
        wid = row["wid"]
        cpu = block.warps[wid].cpu
        assert row["word"] == encode(cpu.modes, "BAR", {"rs1": 1, "rs2": 2})
        cpu.registers["scalar_register", 1] = (99, 99, 99, row["rs1"])
        cpu.registers["scalar_register", 2] = (99, 99, 99, row["rs2"])
        signals = ("pending", "requests", "stores", "mmu0", "mmu1")
        ready = {name: bool(row["ready"] >> i & 1) for i, name in enumerate(signals)}
        if row["status"] == "noncanonical":
            assert row["rtl_index"] != row["simx_index"]
            with pytest.raises(ValueError, match="noncanonical"):
                block.barrier(wid, row["word"], ready=ready)
            continue
        result = block.barrier(wid, row["word"], ready=ready)
        assert bool(result.pending) == row["blocked"]
        assert result.index == row["index"] and result.generation % 2 == row["phase"]
        assert len(result.waiting) == row["count"]
        assert sum(1 << w for w in result.waiting) == row["wait_mask"]
        assert sum(1 << w for w in result.released) == row["release_mask"]
        held += bool(result.pending)
        accepted += not result.pending
    assert (held, accepted) == (6, 7)
    block.finish()
