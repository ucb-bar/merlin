"""Bounded stream expansion using the operator's installed RTL and compilers."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.tools.circt.controller import run

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("name,module,reads,output", [
    ("matrix", "LoopMatmul", [256, 256], 256),
    ("conv", "LoopConv", [16, 256], 16),
    ("matrix", "LoopMatmul", None, None),
])
def test_isolated_controller(tmp_path, name, module, reads, output):
    keys = ("MERLIN_GEMMINI_FIR", "MERLIN_GEMMINI_FACTS", "MERLIN_FIRTOOL", "MERLIN_VERILATOR",
            "MERLIN_RISCV64_UNKNOWN_ELF_GCC")
    if any(not os.getenv(k) for k in keys):
        pytest.skip("requires " + ", ".join(keys))
    fir, facts, firtool, verilator, gcc = [os.environ[k] for k in keys]
    src = ROOT / "tests/fixtures/cca/gemmini" / (name + ".S")
    elf = tmp_path / "example.elf"
    subprocess.run([gcc, "-nostdlib", "-nostartfiles", "-Wl,-e,kernel", src, "-o", elf], check=True)
    out = tmp_path / "evidence"
    args = SimpleNamespace(elf=elf, entry="kernel", target=ROOT / "examples/designs/gemmini/spec",
                           facts=Path(facts), module=module, out=out, cycles=8 if reads is None else 128,
                           fir=Path(fir), firtool=firtool, verilator=verilator)
    if reads is None:
        with pytest.raises(ValueError, match="failed to drain"):
            run(args)
        assert not (out / "controller.json").exists()
        return
    assert run(args) == 0
    receipt = json.loads((out / "controller.json").read_bytes())
    assert not receipt["local_dependencies"]["unresolved_reads"]
    assert receipt["timing"] == "unmeasured"
    rows = receipt["outputs"]
    assert len(rows) == 9 and all("unknown" not in r["effects"] for r in rows)
    assert sorted(b - a for r in rows for a, b in r.get("reads", {}).get("ranges", [])) == reads
    assert [b - a for r in rows for a, b in r.get("writes", {}).get("ranges", [])] == [output]
    assert (out / "cca.mlir").read_text().count('"cca.schedule_dependency"') == 3


@pytest.mark.parametrize("period", [0, 4])
def test_long_reduction_requires_completions(tmp_path, period):
    keys = ("MERLIN_GEMMINI_FIR", "MERLIN_GEMMINI_FACTS", "MERLIN_FIRTOOL", "MERLIN_VERILATOR",
            "MERLIN_RISCV64_UNKNOWN_ELF_GCC")
    if any(not os.getenv(k) for k in keys):
        pytest.skip("requires " + ", ".join(keys))
    fir, facts, firtool, verilator, gcc = [os.environ[k] for k in keys]
    elf = tmp_path / "long.elf"
    src = ROOT / "tests/fixtures/cca/gemmini/long.S"
    subprocess.run([gcc, "-nostdlib", "-nostartfiles", "-Wl,-e,kernel", src, "-o", elf], check=True)
    out = tmp_path / "result"
    args = SimpleNamespace(elf=elf, entry="kernel", target=ROOT / "examples/designs/gemmini/spec",
                           facts=Path(facts), module="LoopMatmul", out=out, cycles=1024, service_period=period,
                           fir=Path(fir), firtool=firtool, verilator=verilator)
    if period == 0:
        with pytest.raises(ValueError, match="failed to drain"):
            run(args)
        return
    assert run(args) == 0
    report = json.loads((out / "controller.json").read_bytes())
    assert report["timing"] == "unmeasured" and report["service"]["policy"] == "periodic_model"
    credits = report["service"]["completions"]
    assert all(c["occupancy"] > 0 and (c["tick"] - 3) % period == 0 for c in credits)
    assert len(credits) == len([e for e in report["outputs"] if e["role"] != "config"])
    assert sum(e["role"] == "compute" for e in report["outputs"]) == 32
    assert not report["unknown_effects"] and not report["local_dependencies"]["unresolved_reads"]


def test_independent_variable_length_controller_with_downstream_stalls(tmp_path):
    from merlin.tools.circt.controller import _harness, _simulate

    if not all(os.getenv(k) for k in ("MERLIN_FIRTOOL", "MERLIN_VERILATOR")):
        pytest.skip("requires firtool and verilator")
    pins = dict(modules=["Walker"], clock="tick", reset="clear", busy="active", input="send", output="receive",
                selector=["op", 8, 3], payload={"address": "x", "count": "y"})
    args = SimpleNamespace(module="Walker", out=tmp_path, cycles=64, fir=ROOT / "tests/fixtures/cca/walker.fir",
                           firtool=os.environ["MERLIN_FIRTOOL"], verilator=os.environ["MERLIN_VERILATOR"])
    inputs = [[5, 255, 3], [1, 42, 0], [4, 10, 2]]
    rows, credits = _simulate(args, pins, inputs, _harness(pins, ready_period=3))
    assert not credits and all(tick % 3 == 0 for tick, *_ in rows)
    assert [payload for _, *payload in rows] == [
        [5, 255, 3], [5, 0, 2], [5, 1, 1], [4, 10, 2], [4, 11, 1]]
