#!/usr/bin/env python3
"""Convert a guarded physical episode log into exact per-phase measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

WINDOW_ID = "atlas.dbg1_c00_delta32.v1"
MEASUREMENT_SCHEMA = "atlas.smolvla.measurement.v1"
PHASE_TAGS = ("PHASE_UPLOAD", "PHASE_IMEM", "PHASE_CONTROL", "PHASE_OUTPUT", "PHASE_RESULT")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"\b([A-Z][A-Z0-9_]*)=([^\s]+)", line))


def one(lines: list[str], tag: str, index: int | None = None) -> dict[str, str]:
    found = []
    for line in lines:
        content = line.strip()
        if content.startswith(tag + " ") or content.startswith(tag + "="):
            parsed = fields(content)
            if index is None or parsed.get("INDEX") == str(index):
                found.append(parsed)
    if len(found) != 1:
        raise ValueError(f"expected one {tag} line for index {index}, got {len(found)}")
    return found[0]


def number(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"missing or invalid {key}: {value}")
    return int(value)


def transfer(byte_count: int, milliseconds: int) -> dict[str, int | float]:
    if byte_count > 0 and milliseconds <= 0:
        raise ValueError("positive-byte physical transfer lacks measurable wall time")
    return {"bytes": byte_count, "seconds": milliseconds / 1000.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--stage-id", required=True)
    parser.add_argument("--invocation", type=int, default=0)
    parser.add_argument("--configuration-id", required=True)
    parser.add_argument("--memory-path-id", default="sophialake_soc_jtag_vmem")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise ValueError("output directory must be fresh")
    manifest = json.loads((args.package / "manifest.json").read_text())
    workload = json.loads(args.workload.read_text())
    if (
        manifest.get("schema") != "merlin.atlas_connected_board_episode.v1"
        or manifest.get("requires_dram") is not False
        or manifest.get("dma_bytes") != 0
        or workload.get("schema") != "atlas.smolvla.workload.v1"
    ):
        raise ValueError("unrecognized package or workload contract")
    stage = next((row for row in workload["stages"] if row["id"] == args.stage_id), None)
    if stage is None or not 0 <= args.invocation < stage["invocations"]:
        raise ValueError("stage or invocation absent from workload")
    lines = args.log.read_text(errors="replace").splitlines()
    if any("DRY_RUN_PASS" in line for line in lines):
        raise ValueError("offline stub output cannot become a physical receipt")
    if not any(line.startswith("Open On-Chip Debugger ") for line in lines):
        raise ValueError("physical OpenOCD banner absent")
    if not any("JTAG tap: riscv.cpu" in line for line in lines):
        raise ValueError("physical JTAG scan evidence absent")
    if not any("HOST_MISA=misa (/64): 0x800000000034112d" in line for line in lines):
        raise ValueError("physical host identity evidence absent")
    end = one(lines, "RUN_RESULT")
    if end.get("RUN_RESULT") != "PASS" or one(lines, "HOST_RESUME_RC").get("HOST_RESUME_RC") != "0":
        raise ValueError("board episode did not pass and resume host")
    count = number(end, "PHASES")
    if end.get("CASE") != f"{manifest['workload']}_prefix_{count}":
        raise ValueError("board log case differs from package")
    if count < 1 or count > manifest["phase_count"] or len(manifest["phases"]) != manifest["phase_count"]:
        raise ValueError("episode phase count differs from manifest")
    verified = one(lines, "ASSETS_VERIFIED")
    if number(verified, "PHASES") != count or verified.get("MANIFEST_SHA256") != sha(
        (args.package / "manifest.json").read_bytes()
    ):
        raise ValueError("board asset preflight differs from package")
    backed = one(lines, "BACKUP_VERIFIED")
    vm_restored = one(lines, "VMEM_RESTORED_BYTES")
    im_restored = one(lines, "IMEM_RESTORED_BYTES")
    if (
        number(backed, "VMEM_BYTES") != 1048576
        or number(vm_restored, "VMEM_RESTORED_BYTES") != 1048576
        or number(im_restored, "IMEM_RESTORED_BYTES") != number(backed, "IMEM_BYTES")
        or vm_restored.get("SHA256") != backed.get("VMEM_SHA256")
        or im_restored.get("SHA256") != backed.get("IMEM_SHA256")
        or number(backed, "WALL_MS") <= 0
    ):
        raise ValueError("backup or restoration byte counts differ")
    receipts = []
    for phase in manifest["phases"][:count]:
        index = phase["index"]
        if phase["name"] not in stage["phases"]:
            raise ValueError(f"phase {phase['name']} absent from workload")
        rows = {tag: one(lines, tag, index) for tag in PHASE_TAGS}
        upload, image, control, output, result = (rows[tag] for tag in PHASE_TAGS)
        if (
            result.get("PHASE_RESULT") != "PASS"
            or number(result, "BOARD_CYCLES") != number(control, "BOARD_CYCLES")
            or number(result, "INSTRET") != number(control, "BOARD_INSTRET")
            or number(control, "BOARD_INSTRET") != phase["model_instret"]
            or number(control, "MODEL_PROFILE_CYCLES") != phase["model_profile_cycles"]
            or number(image, "BYTES") != phase["program_bytes"]
            or image.get("SHA256") != phase["program_sha256"]
            or number(output, "VERIFIED_BYTES") != 1048576
            or output.get("EXPECTED_SHA256") != phase["expected_sha256"]
        ):
            raise ValueError(f"phase {index} result differs from package")
        initial_bytes = sum(u["bytes"] for u in phase["uploads"] if u["kind"] == "initial_state")
        immutable_bytes = sum(u["bytes"] for u in phase["uploads"] if u["kind"] != "initial_state")
        weight_bytes = sum(u["bytes"] for u in phase["uploads"] if u.get("category") == "weights_in")
        unclassified_bytes = immutable_bytes - weight_bytes
        if weight_bytes and unclassified_bytes:
            raise ValueError(f"phase {index} combines timed weight and unclassified uploads")
        if number(upload, "ACTIVATION_BYTES") != initial_bytes or number(upload, "IMMUTABLE_BYTES") != immutable_bytes:
            raise ValueError(f"phase {index} upload bytes differ from package")
        transfers = {
            "initial_state": transfer(initial_bytes, number(upload, "WALL_MS") if initial_bytes else 0),
            "unclassified_input": transfer(unclassified_bytes, number(upload, "WALL_MS") if unclassified_bytes else 0),
            "activation_in": transfer(0, 0),
            "weights_in": transfer(weight_bytes, number(upload, "WALL_MS") if weight_bytes else 0),
            "imem_in": transfer(phase["program_bytes"], number(image, "WALL_MS")),
            "output_out": transfer(1048576, number(output, "WALL_MS")),
            "control": transfer(0, number(control, "WALL_MS")),
            "restore": transfer(
                1048576 + number(backed, "IMEM_BYTES") if index == count - 1 else 0,
                number(vm_restored, "WALL_MS") + number(im_restored, "WALL_MS") if index == count - 1 else 0,
            ),
        }
        receipt = {
            "schema": MEASUREMENT_SCHEMA,
            "model_revision": workload["model_revision"],
            "quantization_id": workload["quantization_id"],
            "stage_id": args.stage_id,
            "invocation": args.invocation,
            "phase_id": phase["name"],
            "backend": "board",
            "memory_scenario": "board_no_dram",
            "configuration_id": args.configuration_id,
            "memory_path_id": args.memory_path_id,
            "window_id": WINDOW_ID,
            "program_sha256": phase["program_sha256"],
            "input_sha256": phase["staged_vmem_sha256"],
            "output_sha256": phase["expected_sha256"],
            "output_validated": True,
            "target_cycles": number(control, "BOARD_CYCLES"),
            "instret": number(control, "BOARD_INSTRET"),
            "vmem_high_water_bytes": 1048576,
            "imem_bytes": phase["program_bytes"],
            "dram_bytes": 0,
            "dma_bytes": 0,
            "inference_transfer_qualified": False,
            "transfers": transfers,
            "board_log_sha256": sha(args.log.read_bytes()),
            "episode_manifest_sha256": sha((args.package / "manifest.json").read_bytes()),
            "episode_phase_index": index,
        }
        receipts.append(receipt)
    args.out_dir.mkdir(parents=True)
    phase_digits = max(2, len(str(count - 1)))
    for index, receipt in enumerate(receipts):
        (args.out_dir / f"phase-{index:0{phase_digits}d}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (args.out_dir / "receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")
    (args.out_dir / "episode.json").write_text(
        json.dumps(
            {
                "schema": "merlin.atlas_physical_board_episode.v1",
                "phase_count": count,
                "board_log_sha256": sha(args.log.read_bytes()),
                "manifest_sha256": sha((args.package / "manifest.json").read_bytes()),
                "backup_bytes": number(backed, "VMEM_BYTES") + number(backed, "IMEM_BYTES"),
                "backup_wall_seconds": number(backed, "WALL_MS") / 1000.0,
                "restore_bytes": 1048576 + number(backed, "IMEM_BYTES"),
                "host_resumed": True,
                "inference_transfer_qualified": False,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"phases": count, "out_dir": str(args.out_dir), "board_log_sha256": sha(args.log.read_bytes())}))


if __name__ == "__main__":
    main()
