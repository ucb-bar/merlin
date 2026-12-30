"""Bounded stream expansion using the operator's installed RTL and compilers."""

import json
import os
import subprocess
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.testgen.qualification.controller_order import check
from merlin.tools.circt.controller import run

ROOT = Path(__file__).resolve().parents[4]


def _controller(tmp_path, name, module, *flags, cycles=128):
    keys = ("MERLIN_GEMMINI_FIR", "MERLIN_GEMMINI_FACTS", "MERLIN_FIRTOOL", "MERLIN_VERILATOR",
            "MERLIN_RISCV64_UNKNOWN_ELF_GCC")
    if any(not os.getenv(k) for k in keys):
        pytest.skip("set " + ", ".join(keys))
    fir, facts, firtool, verilator, gcc = [os.environ[k] for k in keys]
    src = ROOT / "tests/fixtures/cca/gemmini" / (name + ".S")
    elf = tmp_path / "example.elf"
    subprocess.run([gcc, "-nostdlib", "-nostartfiles", "-Wl,-e,kernel", *flags, src, "-o", elf], check=True)
    return SimpleNamespace(
        elf=elf, entry="kernel", target=ROOT / "examples/designs/gemmini/spec",
        facts=Path(facts), module=module, out=tmp_path / "evidence", cycles=cycles,
        fir=Path(fir), firtool=firtool, verilator=verilator,
    )


def test_two_convolution_launches_share_a_single_accumulator(tmp_path):
    args = _controller(tmp_path, "conv", "LoopConv", "-DSPLIT_REDUCTION", cycles=512)
    args.service_period, args.ready_period = 5, 3
    assert run(args) == 0
    result = check(args.target, args.facts, args.out, elf=args.elf)
    assert len(result["launches"]) == 2 and result["checked"] == 4
    assert result["dma_union"]["reads"]["bytes"] == 544
    assert result["dma_union"]["writes"]["bytes"] == 16
    local = result["local_dependencies"]
    assert not result["unknown_effects"] and not local["unresolved_reads"]
    # The fill reaches product one, which reaches product two, then the store.
    rows = json.loads((args.out / "controller.json").read_text())["outputs"]
    chain = [i for i, r in enumerate(rows) if r["command"] in {"LOAD3_CMD", "COMPUTE_AND_FLIP_CMD", "STORE_CMD"}]
    assert [rows[i]["role"] for i in chain] == ["load", "compute", "compute", "store"]
    edges = [(e["producer"], e["consumer"]) for e in local["examples"] if e["read"]["memory"] == "accumulator"]
    assert edges == list(pairwise(chain))


@pytest.mark.parametrize("name,module,reads,output,continuation", [
    ("matrix", "LoopMatmul", [256, 256], 256, False),
    ("conv", "LoopConv", [16, 256], 16, False),
    ("conv", "LoopConv", [16, 256], 16, True),
    ("matrix", "LoopMatmul", None, None, False),
])
def test_isolated_controller(tmp_path, name, module, reads, output, continuation):
    flags = ["-DCONTINUE_REDUCTION"] if continuation else []
    args = _controller(tmp_path, name, module, *flags, cycles=8 if reads is None else 128)
    out, elf = args.out, args.elf
    if reads is None:
        with pytest.raises(ValueError, match="failed to drain"):
            run(args)
        assert not (out / "controller.json").exists()
        return
    assert run(args) == 0
    receipt = json.loads((out / "controller.json").read_bytes())
    initialize = name == "conv" and not continuation
    assert receipt["local_dependencies"]["unresolved_reads"] == int(continuation)
    assert receipt["timing"] == "unmeasured"
    rows = receipt["outputs"]
    assert len(rows) == (11 if initialize else 9)
    assert all("unknown" not in r["effects"] for r in rows)
    assert sorted(b - a for r in rows for a, b in r.get("reads", {}).get("ranges", [])) == reads
    assert [b - a for r in rows for a, b in r.get("writes", {}).get("ranges", [])] == [output]
    assert (out / "cca.mlir").read_text().count('"cca.schedule_dependency"') == 3 + int(initialize)

    verified = check(args.target, args.facts, out, elf=elf)
    assert verified["input_evidence"] == "replayed_elf"
    assert verified["dma_union"]["reads"]["bytes"] == sum(reads)
    assert verified["dma_union"]["writes"]["bytes"] == output
    local = verified["local_dependencies"]
    assert local == receipt["local_dependencies"]
    if initialize:
        seed, = [e for e in local["examples"] if e["read"]["memory"] == "accumulator"
                 and rows[e["consumer"]]["role"] == "compute"]
        fill = rows[seed["producer"]]
        assert fill["fields"]["host_address"] == 0 and fill["reads"]["ranges"] == []
    if continuation:
        missing, = local["unresolved_examples"]
        assert missing["reason"] == "missing_producer"
        assert missing["read"]["memory"] == "accumulator"
        assert rows[missing["consumer"]]["command"] == "COMPUTE_AND_FLIP_CMD"
        # A changed diagnostic cannot be justified by updating its citation.
        receipt.pop("citation")
        saved = receipt["local_dependencies"].pop("unresolved_examples")
        write_pretty_json(out / "controller.json", receipt | {"citation": canonical_sha256(receipt)})
        assert check(args.target, args.facts, out)["local_dependencies"] == local
        receipt["local_dependencies"]["unresolved_examples"] = [dict(saved[0], consumer=0)]
        write_pretty_json(out / "controller.json", receipt | {"citation": canonical_sha256(receipt)})
        with pytest.raises(ValueError, match="storage evidence"):
            check(args.target, args.facts, out)
    if name == "matrix":
        _check_tampering(args, receipt)


def _check_tampering(args, receipt):
    """A replacement hash must not make an invented expansion or dependency true."""
    from copy import deepcopy

    out = args.out
    evidence = out / "controller.json"
    original = {f: (out / f).read_bytes() for f in ("lifted.json", "cca.mlir", "controller.json")}

    def rehash(report):
        report.pop("citation", None)
        report["citation"] = canonical_sha256(report)
        write_pretty_json(evidence, report)

    def reject(pattern):
        with pytest.raises(ValueError, match=pattern):
            check(args.target, args.facts, out)
        for name, data in original.items():
            (out / name).write_bytes(data)

    for field, pattern in (("design_sha256", "specification"), ("harness_sha256", "harness"),
                           ("input_sha256", "payloads")):
        rehash({**receipt, field: "0" * 64})
        reject(pattern)
    rehash({**receipt, "timing": "measured"})
    reject("receipt")
    report = deepcopy(receipt)
    report["pressure"]["busy_ticks"] += 1
    rehash(report)
    reject("pressure")
    lift = json.loads(original["lifted.json"])
    lift["hardware_loops"][0]["product_sequence"]["uses"] += 1
    write_pretty_json(out / "lifted.json", lift)
    rehash({**receipt, "lift_sha256": sha256_file(out / "lifted.json")})
    reject("configuration stream")
    (out / "cca.mlir").write_bytes(original["cca.mlir"].replace(b"cca.schedule_dependency", b"cca.issue"))
    rehash({**receipt, "cca_sha256": sha256_file(out / "cca.mlir")})
    reject("CCA or storage")
    with pytest.raises(ValueError, match="executable"):
        check(args.target, args.facts, out, elf=evidence)


@pytest.mark.parametrize("period", [0, 4])
def test_long_reduction_requires_completions(tmp_path, period):
    keys = ("MERLIN_GEMMINI_FIR", "MERLIN_GEMMINI_FACTS", "MERLIN_FIRTOOL", "MERLIN_VERILATOR",
            "MERLIN_RISCV64_UNKNOWN_ELF_GCC")
    if any(not os.getenv(k) for k in keys):
        pytest.skip("set " + ", ".join(keys))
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
