"""Isolated elaboration of the pinned stack and receiver expressions.

The wrapper supplies accepted events. It contains no LSU, warp scheduler
arbitration, mailbox traffic, or modeled device completion.
"""

import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.contracts.authored import load_systems
from merlin.tools.cca.lifting import load_elf
from merlin.verification.warp_program import replay
from tests.integration.contracts.chisel import build, pinned_sources, template
from tests.integration.contracts.test_system_issuer import DESIGN, invocation, source

HARNESS = Path(__file__).parent / "mailbox_reference"


def extract(target, roots):
    pins = json.loads((DESIGN / "provenance/sources.json").read_bytes())["capacity_review"]
    loaded = {}
    for name, root in roots.items():
        loaded.update(pinned_sources(root, pins[name]))
    for name in ("Activation", "NormCmd", "LocalAddr"):
        (target / f"{name}.scala").write_text(loaded[name])
    (target / "Probe.scala").write_text(template(HARNESS / "Probe.scala.in", loaded))


@pytest.fixture(scope="module")
def rtl(tmp_path_factory):
    roots = {"radiance": "MERLIN_TEST_MAILBOX_SIMT", "receiver": "MERLIN_TEST_MAILBOX_MATRIX"}
    if not all(os.environ.get(var) for var in roots.values()):
        pytest.skip("set MERLIN_TEST_MAILBOX_SIMT and MERLIN_TEST_MAILBOX_MATRIX to repositories with pinned commits")
    out = tmp_path_factory.mktemp("mailbox")
    extract(out, {name: os.environ[var] for name, var in roots.items()})
    build(out, HARNESS, "gemmini.Emit", "WarpScheduler", "Receiver")
    return out


def drive(rtl, module, events, *, refused_pc=None):
    text = "".join(" ".join(map(str, event)) + "\n" for event in events)
    cmd = rtl / f"obj{module}" / f"V{module}"
    result = subprocess.run([cmd], input=text, capture_output=True, text=True, check=False)
    if refused_pc is not None:
        assert result.returncode and "ipdom stack is full" in result.stdout + result.stderr
        assert result.stdout.splitlines()[len(events) - 1].startswith(f"{refused_pc} ")
    else:
        result.check_returncode()
    lines = result.stdout.splitlines()
    if refused_pc is not None:
        lines = lines[:len(events) - 1]
    return [tuple(map(int, line.split())) for line in lines]


def test_stack_independent_warps(rtl):
    events, expected = [], []
    for pop in (0, 1):
        for warp in range(8):
            for i in range(8):
                pc = 0x1000 + 8 * i
                events.append((warp, pc, 65535, 65535 * (warp % 2), 0, pop))
                expected.append((pc, 7 - i if pop else i + 1, 65535, 0))
    assert drive(rtl, "WarpScheduler", events) == expected


@pytest.mark.parametrize("fmt", ["fp8", "fp4"])
def test_payload_and_archived_functional_dump(fmt):
    root = source("MERLIN_TEST_ISSUER_SRC", "mx-gemmini-mlir")
    directory = root / f"docs/evidence/{fmt}_vpu_muon_payload_266c593"
    archive = json.loads((directory / "index.json").read_bytes())
    for key, digest in archive["files_sha256"].items():
        assert sha256_file(directory / key) == digest

    # Compare the saved memory dump directly with the linked expected bytes.
    # This does not reproduce the patched simulator run or validate its timing.
    elf = directory / "mx_kernel.elf"
    program = load_elf(elf)
    symbols = program.symbols
    receipt = json.loads((directory / "patched_cyclotron_qualification.json").read_bytes())
    assert receipt["compiler_elf_sha256"] == program.sha256
    assert receipt["qualification"] == "experimental_functional_model_only"
    dump = gzip.decompress((directory / "patched_cyclotron_gmem.bin.gz").read_bytes())
    assert {r["gmem_sha256"] for r in receipt["runs"]} == {hashlib.sha256(dump).hexdigest()}
    base = symbols["mx_mismatch_count"]
    assert int.from_bytes(dump[:4], "little") == 0
    done = symbols["mx_completed"] - base
    assert int.from_bytes(dump[done:done+4], "little") == 1
    start = symbols["output_bf16"] - base
    def linked(name, size):
        address = symbols[name]
        (payload,) = [data[address-a:address-a+size] for a, data, _ in program.segments
                      if a <= address and address + size <= a + len(data)]
        return payload

    bundle = root / archive["source_bundle"]
    manifest = bundle / "manifest.json"
    payload = json.loads((directory / "payload_manifest.json").read_bytes())
    assert sha256_file(manifest) == payload["bundle_manifest_sha256"]
    inputs = json.loads(manifest.read_bytes())["resources"]
    for name in ("activation", "activation_scales", "weight", "weight_scales", "golden_bf16"):
        path = bundle / inputs[name]["file"]
        assert sha256_file(path) == inputs[name]["sha256"]
        if name != "golden_bf16":
            assert linked(name, inputs[name]["bytes"]) == path.read_bytes()

    # Independently apply the scalar epilogue to the source matrix golden.
    # Doubling these finite values in FP32 is exact at BF16 precision.
    gold = np.fromfile(bundle / inputs["golden_bf16"]["file"], "<u2").reshape(256, 256)
    doubled = (gold.astype("<u4") << 16).view("<f4") * np.float32(2)
    assert np.isfinite(doubled).all() and not np.any(doubled.view("<u4") & 0xFFFF)
    linear = (doubled.view("<u4") >> 16).astype("<u2")
    tiled = linear.reshape(2, 128, 2, 128).transpose(0, 2, 1, 3)
    correct, wrong = (linear, tiled) if fmt == "fp8" else (tiled, linear)
    size = 2 * 65536
    expected = linked("mx_expected_bf16", size)
    assert correct.tobytes() == expected and wrong.tobytes() != expected
    assert hashlib.sha256(expected).hexdigest() == receipt["expected_bf16_sha256"]
    assert dump[start:start+size] == expected

    sources = []
    (cluster,), _ = load_systems(DESIGN / "spec", components=sources)
    for mask in (1, 65535):
        result = replay(cluster, sources, elf, invocation(program.sha256, mask))
        assert result["reason"] == "divergence stack full" and result["counts"]["AUIPC"] == 6
        assert result["pc"] == symbols["mx_issue"] + 0x360


@pytest.mark.parametrize("mask", [1, 65535])
@pytest.mark.parametrize("entry", ["disabled", "enabled", "direct", "fp4", "fp8"])
def test_stack_at_linked_sites(rtl, mask, entry):
    root = source("MERLIN_TEST_ISSUER_SRC", "mx-gemmini-mlir")
    evidence = root / "docs/evidence"
    if entry in ("fp4", "fp8"):
        folder = evidence / f"{entry}_vpu_muon_payload_266c593"
        elf = folder / "mx_kernel.elf"
        assert sha256_file(elf) == json.loads((folder / "index.json").read_bytes())["files_sha256"][elf.name]
    else:
        elf = evidence / "fp8_vpu_muon_mmio_object_266c593/link_probe/link_probe.elf"

    sources = []
    (cluster,), _ = load_systems(DESIGN / "spec", components=sources)
    call = invocation(sha256_file(elf), mask, direct=entry == "direct", enable=entry == "enabled")
    result = replay(cluster, sources, elf, call)
    events, expected = [], []
    active = mask
    for step in result["control_prefix"]:
        if step["instruction"] not in {"WARP_SPLIT_NOT", "WARP_SPLIT", "WARP_JOIN"}:
            continue
        invert = int(step["instruction"] == "WARP_SPLIT_NOT")
        pop = int(step["instruction"] == "WARP_JOIN")
        # Lane zero is selected by the worker. The issuer's bounds checks are uniform.
        events.append((0, step["pc"], active, 1 if invert else active, invert, pop))
        active = step["active"]
        resume = step["next"] if pop and step["next"] != step["pc"] + 8 else 0
        expected.append((step["pc"], step["depth"], active, resume))

    refused = None
    if entry != "disabled":
        assert result["reason"] == "divergence stack full"
        refused = result["pc"]
        events.append((0, refused, active, active, 0, 0))
    else:
        assert result["status"] == "returned" and expected[-1][1:] == (0, mask, 0)
    assert drive(rtl, "WarpScheduler", events, refused_pc=refused) == expected


@pytest.mark.parametrize("fmt,loads,wrap", [("fp8", 1024, 8192), ("fp4", 512, 4096)])
def test_physical_address_and_overlap_guard(rtl, fmt, loads, wrap):
    root = source("MERLIN_TEST_ISSUER_SRC", "mx-gemmini-mlir")
    path = root / f"docs/evidence/{fmt}_vpu_muon_mmio_object_266c593/physical_program.json.gz"
    manifest = json.loads((path.parent / "object_manifest.json").read_bytes())
    profile = json.loads((root / "profiles/gemmini-mx-cleanup-266c593/MxE4M3Fp4VpuGemminiRocketConfig.json").read_bytes())
    assert canonical_sha256(profile, trailing_newline=True) == manifest["profile_sha256"]
    assert profile["transport"] == "rocket_rocc" and profile["resources"]["vpu"]
    (cluster,), _ = load_systems(DESIGN / "spec")
    capacity = cluster.fabric.receiver_storage()
    for store, small, large in (("scratchpad", 8192, 16384), ("accumulator", 256, 512)):
        assert capacity[store]["rows"] == small
        assert profile["resources"][store + "_bytes"] == capacity[store]["row_bytes"] * large
    events, rows, bounds = [], [], set()
    k = j = 0
    for step in json.loads(gzip.decompress(path.read_bytes()))["steps"]:
        if not (cmd := step["command"]):
            continue
        raw = cmd["rs2"]["immediate"]
        if cmd["funct"] == 2:
            assert raw >> 32 == 0x00100010
            base = raw & 0xFFFFFFFF
            rows.extend(range(base, base + 16))
            events.append((base, 16, 0, 0, 0))
        elif cmd["funct"] == 9:
            k, j = raw >> 32, raw >> 16 & 65535
        elif cmd["funct"] == 24:
            assert k and j
            bounds.add((raw, k, j))
        elif cmd["funct"] == 8:
            assert raw & (1 << 9)  # Scratchpad-only launch selects the programmed B end.
    assert len(events) == loads
    physical = drive(rtl, "Receiver", events)
    wrapped = 0
    for row, (small, bank, offset, large, bank2, offset2) in zip(rows, physical, strict=True):
        assert large == row == 4096 * bank2 + offset2
        assert small == row % 8192 == 2048 * bank + offset
        wrapped += row != small
    assert wrapped == wrap

    assert {end for end, _, _ in bounds} == ({16384} if fmt == "fp8" else {12288, 16384})
    for end, k, j in bounds:
        span = k * j * 16
        actual, control = drive(rtl, "Receiver", [(0, 0, b, k, j) for b in (end, end - 8192)])
        first = end - 8192 - span
        assert actual == (end % 16384, first, 0, end, end - span, span)
        assert control == (end - 8192, first, span) * 2
