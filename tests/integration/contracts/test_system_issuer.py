"""Check a profiled handoff and static command sites from two separate upstream artifacts."""

import gzip
import hashlib
import json
import os
import struct
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_systems
from merlin.contracts.isa.encoding import decode
from merlin.verification.handoffs import check_collectives

DESIGN = Path("examples/designs/radiance")


@pytest.fixture(scope="module")
def system():
    (profile,), _ = load_systems(DESIGN / "spec")
    return profile


def source(variable, repository):
    if variable not in os.environ:
        pytest.skip(f"set {variable} to the pinned reference checkout")
    root = Path(os.environ[variable])
    sources = json.loads((DESIGN / "provenance/sources.json").read_text())
    for path, digest in sources["sources"][repository]["sha256"].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
    return root


def test_profile_is_explicit(system):
    root = source("MERLIN_TEST_CLUSTER_SRC", "radiance-mlir")
    text = (root / "tests/mixed_attention.mlir").read_text()
    with pytest.raises(ValueError, match="profile"):
        check_collectives(system, text)
    # Keep the original U250 input separate. Exercise the simulator profile structurally.
    profile = system.fabric.collective
    text = text.replace("u250-e4m3", profile.profile).replace(
        "2acc27561a647e54a91828d443e4bad8f0859527ad066b5613225803c6f343b6", profile.sha256)
    assert check_collectives(system, text)["sites"][0]["participants"] == 8
    for count in (1, 16):
        with pytest.raises(ValueError, match="participating"):
            check_collectives(system, text.replace("num_warps = 8", f"num_warps = {count}"))


def test_gateway_object(system, tmp_path):
    root = source("MERLIN_TEST_ISSUER_SRC", "mx-gemmini-mlir")
    obj = root / "docs/evidence/fp8_vpu_muon_mmio_object_266c593/mx_issue.o"
    section = tmp_path / "code"
    subprocess.run(["llvm-objcopy", "--dump-section", f".text.mx_issue={section}", obj, tmp_path / "copy.o"],
                   check=True)
    modes = load_design("examples/designs/muon/spec").isa["instructions"]
    box = system.fabric.mailbox
    instructions = []
    traps = 0
    for word, in struct.iter_unpack("<Q", section.read_bytes()):
        if word == 0x0000C00000020073:
            traps += 1
            instructions.append(("trap", {}))
        else:
            instructions.append(decode(modes, word))
    assert len(instructions) == 35528 and traps == 1023

    # Project static instruction sites. A loop backedge may revisit the same busy load.
    writes, groups, polls = [], [], []
    expected_polls = []
    busy_base = None
    for i, (name, args) in enumerate(instructions):
        if args.get("rd") == 85:
            busy_base = (name, args)
        if name == box.store:
            assert args["rs1"] == 16 and args["imm_high"] == 0
            writes.append(args["imm_low"])
        if name == box.load:
            assert args["rs1"] == 85 and args["imm_high"] == args["imm_low"] == 0
            assert busy_base == ("ADDI", {"rs1": 16, "rd": 85, "imm_low": box.busy, "imm_high": 0})
            polls.append(i)
        if name == box.fences[0]:
            count, remainder = divmod(len(writes), len(box.writes))
            assert not remainder and tuple(writes) == box.writes * count
            groups.append(count)
            writes.clear()
            assert tuple(n for n, _ in instructions[i:i+2]) == box.fences
            # The first group materializes the busy address. Later groups reuse it.
            start = i + len(box.fences)
            if instructions[start][0] == "ADDI":
                start += 1
            expected_polls.extend((start, start + 6))
    assert not writes and groups == [5] + [2, 258, 4, 1, 129] * 4
    assert polls == expected_polls and len(polls) == 2 * len(groups)


def physical_packets(fmt):
    root = source("MERLIN_TEST_ISSUER_SRC", "mx-gemmini-mlir")
    evidence = root / f"docs/evidence/{fmt}_vpu_muon_mmio_object_266c593"
    manifest = json.loads((evidence / "object_manifest.json").read_bytes())
    program = gzip.decompress((evidence / "physical_program.json.gz").read_bytes())
    assert hashlib.sha256(program).hexdigest() == manifest["physical_program_sha256"]
    bases = {item["name"]: (item["position"] + 1) * 0x100000 for item in manifest["buffer_abi"]}

    def value(field):
        if field["immediate"] is not None:
            return field["immediate"]
        raw = bases[field["buffer"]] + field["byte_offset"]
        assert raw < 1 << 32
        raw |= manifest["radiance_host_gpu_dram_base"]
        assert not field["address_mask"] or raw & ~field["address_mask"] == 0
        return raw << field.get("address_shift", 0) | field["or_bits"]

    packets = []
    receipt = json.loads(program)
    for step in receipt["steps"]:
        if cmd := step["command"]:
            header = 0x7B | 3 << 12 | 1 << 15 | 2 << 20 | cmd["funct"] << 25
            packets.append([header, value(cmd["rs1"]), value(cmd["rs2"])])
    return manifest, receipt, packets


@pytest.mark.parametrize("fmt,count,outside,first,gaps", [
    ("fp8", 1581, 512, 137, 4), ("fp4", 1101, 256, 41, 8),
])
def test_physical_gateway_program(fmt, count, outside, first, gaps):
    """Recover command values from the independent physical program with synthetic ABI addresses."""
    from merlin.verification.mailbox import packet_bounds

    manifest, _, packets = physical_packets(fmt)
    sources = []
    (cluster,), _ = load_systems(DESIGN / "spec", components=sources)
    assert cluster.fabric.mailbox.page.base == manifest["radiance_gateway_control_base"]
    check = packet_bounds(cluster, sources, packets)
    assert check["packets"] == count and check["status"] == "out_of_range"
    assert check["outside"] == {"MVIN.mvin": outside} and check["examples"][0]["index"] == first
    assert check["exclusive_high_water"]["scratchpad"] == 16384
    assert check["capacity"]["scratchpad"]["rows"] == 8192
    assert len(check["unavailable"]) == 4
    assert all(x["command"].startswith("VPU_EXEC.") for x in check["unavailable"])
    with pytest.raises(ValueError, match="VPU_EXEC unavailable"):
        cluster.fabric.mailbox.port.decode(sources[1], tuple(map(tuple, packets)))
    rows = check["launch_rows"]
    assert (rows["launches"], rows["outside"], rows["incomplete"]) == (gaps, gaps, 0)
    assert not rows["completion_checked"]
    for index, launch in enumerate(rows["examples"]):
        assert launch["slot"] == index % 2
        lhs, rhs, result = launch["uses"]
        assert lhs["in_bounds"] and not rhs["in_bounds"]
        count = 128 if fmt == "fp8" else 32
        for read in (lhs, rhs):
            assert read["preceding_moves"] == {"packets": count, "missing_rows": 0, "repeated_rows": 0}
        if fmt == "fp4" and index % 2 == 0:
            assert result["status"] == "inactive"
        else:
            assert result["rows"] == ([2048, 4096] if fmt == "fp8" else [512, 2560])
    assert sum(check["unresolved"].values()) == gaps
    assert all(key.startswith("LOOP_WS.loop_ws:") for key in check["unresolved"])
    assert check["non_row_controls"] == {"translation_flush": 1}
    transfers = check["plane_transfers"]
    assert transfers["requests"] == 2 * gaps and transfers["payload_bytes"] == 8192
    assert not transfers["completion_checked"]
    ends = check["invalid_row_settings"]
    assert len(ends) == (4 if fmt == "fp8" else 8)
    assert all(e["field"] == "b" and e["maximum"] == 8192 and e["exclusive_end"] for e in ends)
    assert {(e["value"], e["low_bits"]) for e in ends} == (
        {(16384, 0)} if fmt == "fp8" else {(16384, 0), (12288, 12288)}
    )

    # A counterfactual row shift isolates the capacity check. Aliasing and controller
    # internals remain unresolved, so this must never become an execution receipt.
    from merlin.contracts.isa.encoding import encode_payload

    modes = {mode["id"]: mode for mode in sources[1].isa["instructions"]}
    shifted = [packet.copy() for packet in packets]
    port = cluster.fabric.mailbox.port
    for raw, packet in zip(shifted, port.inspect(sources[1], tuple(map(tuple, packets))), strict=True):
        name = packet["instruction"]
        fields = packet["fields"].get("rs2", {})
        if name == "MVIN" and not fields["destination_is_accumulator"] and fields["destination_row"] >= 8192:
            fields["destination_row"] -= 8192
        elif name == "LOOP_WS_CONFIG_SPAD_AB" and fields["b"] > 8192:
            fields["b"] -= 8192
        else:
            continue
        raw[2] = encode_payload(modes[name], packet["form"], packet["fields"])["rs2"]
    shifted_check = packet_bounds(cluster, sources, shifted)
    assert shifted_check["unavailable"] == check["unavailable"]
    assert shifted_check["status"] == "unavailable" and not shifted_check["outside"]
    assert not shifted_check["invalid_row_settings"]
    assert shifted_check["launch_rows"]["outside"] == 0
    assert shifted_check["launch_rows"]["incomplete"] == 0
    first_launch = rows["examples"][0]["index"]
    first_batch = shifted[:first_launch + 1]
    # A missing transfer is invisible to an endpoint or high-water check.
    missing = first_batch[:first] + first_batch[first + 1:]
    sample = packet_bounds(cluster, sources, missing)["launch_rows"]["examples"][0]
    assert sample["uses"][1]["preceding_moves"]["missing_rows"] == 16
    # A legal end point can result in a negative operand start.
    bad = [p.copy() for p in first_batch]
    bad[-2][2] = 1
    result = packet_bounds(cluster, sources, bad)
    assert not result["invalid_row_settings"] and not result["outside"]
    assert result["status"] == "out_of_range"
    assert result["launch_rows"]["examples"][0]["uses"][1]["status"] == "invalid_range"

    larger = replace(cluster, fabric=replace(cluster.fabric, size_bytes=256 * 1024))
    check = packet_bounds(larger, sources, packets)
    assert check["status"] == "unavailable" and not check["outside"]


@pytest.fixture(scope="module")
def linked_call():
    from merlin.common.digest import sha256_file

    root = source("MERLIN_TEST_ISSUER_SRC", "mx-gemmini-mlir")
    elf = root / "docs/evidence/fp8_vpu_muon_mmio_object_266c593/link_probe/link_probe.elf"
    sources = []
    (cluster,), _ = load_systems(DESIGN / "spec", components=sources)
    return cluster, sources, elf, sha256_file(elf)


def invocation(digest, mask, *, enable=False, direct=False, block=0):
    # Synthetic ABI. Give each lane its own stack and distinguish lane from block selection.
    top = 0x80000000
    sp = [top - i * 0x4000 for i in range(16)]
    regs = {str(i): 0 for i in range(1, 128)}
    regs.update({"1": 0x1000, "2": sp, "11": list(range(16)), "12": 1, "13": block})
    if direct:
        regs.update({str(i): (i - 9) << 20 for i in range(10, 16)})
        regs["16"] = 0x84000
    return {"component": "core0/simt", "entry": "mx_issue" if direct else "_ZL6workerPvjjj",
                "elf_sha256": digest, "return_pc": 0x1000, "active": mask, "data_space": "global",
                "stack": [top - 16 * 0x4000, top], "registers": {"scalar_register": regs},
                "initialize": {"mx_probe_enable": "01000000"} if enable else {}}


@pytest.mark.parametrize("mask", [1, 0xFFFF])
def test_linked_gateway_control_prefix_exhausts_frames(linked_call, mask):
    from merlin.verification.warp_program import replay

    cluster, sources, elf, digest = linked_call
    baseline = replay(cluster, sources, elf, invocation(digest, mask))
    assert baseline["status"] == "returned" and baseline["peak_depth"] == 1
    assert baseline["counts"]["AUIPC"] == 1 and "JAL" not in baseline["counts"]
    assert baseline["memory"] == {"writes": 2 * mask.bit_count(), "reads": 2 * mask.bit_count() + 1}
    bypass = replay(cluster, sources, elf, invocation(digest, mask, enable=True, block=1))
    assert bypass["status"] == "returned" and "AUIPC" not in bypass["counts"]

    direct = replay(cluster, sources, elf, invocation(digest, mask, direct=True))
    enabled = replay(cluster, sources, elf, invocation(digest, mask, enable=True))
    assert enabled["counts"]["JAL"] == 1
    for result, offset in ((direct, 0x390), (enabled, 0x360)):
        assert result["status"] == "incomplete" and result["reason"] == "divergence stack full"
        assert result["pc"] == direct["entry_pc"] + offset
        assert result["peak_depth"] == result["depth_limit"] == 8
        assert not result["device_executed"]
    assert direct["counts"]["WARP_SPLIT"] == 8 and enabled["counts"]["WARP_SPLIT"] == 7
    if mask != 1:
        split, branch, join = enabled["control_prefix"][:3]
        assert split["active"] == 0xFFFE and join["active"] == 1
        assert join["next"] == branch["pc"] and join["depth"] == 1


def test_checked_call_frame_and_budget(linked_call):
    from merlin.verification.warp_program import replay

    cluster, sources, elf, digest = linked_call
    call = invocation(digest, 1)
    for change in ({"elf_sha256": "0" * 64}, {"stack": [0, 2**32]}, {"initialize": {"mx_issue": "01"}},
                   {"stack": [0x90000000, 0x90000800]}, {"data_space": "shared", "stack": [0, 4096]},
                   {"active": 0}, {"limit": False}, {"registers": {"scalar_register": {"0": 1}}},
                   {"return_pc": 0x10002110}, {"component": "absent"}):
        with pytest.raises(ValueError):
            replay(cluster, sources, elf, call | change)
    result = replay(cluster, sources, elf, call | {"limit": 1})
    assert result["status"] == "incomplete" and result["instructions"] == 1 and result["word"] is None
    result = replay(cluster, sources, elf, call | {"stack": [0, 0x1000]})
    assert "outside call frame" in result["reason"] and result["memory"] == {}
