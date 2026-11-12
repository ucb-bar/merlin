#!/usr/bin/env python3
"""Package exact profiled expert MLP states for a guarded no-DRAM board episode."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

VMEM_BYTES = 1048576
IMEM_LIMIT = 65536
PROFILE_WINDOW = "atlas.dbg1_c00_delta32.v1"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
PROFILE_PASS = "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, size: int, digest: str) -> bytes:
    data = path.read_bytes()
    if len(data) != size or sha(data) != digest:
        raise ValueError(f"size or SHA differs: {path.name}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--compile-dir", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")

    source_raw = args.model_receipt.read_bytes()
    model = json.loads(source_raw)
    schedule_raw = args.source_manifest.read_bytes()
    schedule = json.loads(schedule_raw)
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    if (
        model.get("schema") != "merlin.expert_full_layer_bounded_model.v1"
        or model.get("model_source", {}).get("revision") != MODEL_REVISION
        or model.get("measurement_window_id") != PROFILE_WINDOW
        or model.get("random_init_seeds") != [317, 719]
        or model.get("runs", [None, None])[0] != model.get("runs", [None, None])[1]
        or model.get("requires_dram") is not False
        or model.get("dma_instruction_count") != 0
        or model.get("board_runs") != 0
        or model.get("abi_sha256") != sha(abi_raw)
        or model.get("virtual_sha256") != abi.get("sources_sha256")
        or model.get("state_export", {}).get("bytes_per_image") != VMEM_BYTES
        or model.get("state_export", {}).get("seed") != 317
        or Path(model["state_export"]["directory"]).resolve() != args.state_dir.resolve()
        or schedule.get("schema") != "merlin.expert_full_layer_phase_manifest.v1"
        or schedule.get("source_abi_sha256") != sha(abi_raw)
        or schedule.get("requires_dram") is not False
        or schedule.get("dma_bytes") != 0
        or len(schedule.get("phases", [])) != 174
        or len(model.get("runs", [[]])[0]) != 174
    ):
        raise ValueError("profiled model, source ABI, or ordered upload schedule differs")
    if (
        model["down_output_sha256"]
        != json.loads((Path(__file__).with_name("evidence") / "smolvla-expert-full-m50n720-model-v1.json").read_text())[
            "down_output_sha256"
        ]
    ):
        raise ValueError("profiled and unprofiled natural outputs differ")

    # The raw profiler receipt names a task-local state directory. Publish an
    # equivalent portable receipt while retaining the raw receipt's SHA.
    model["state_export"] = dict(model["state_export"])
    model["state_export"]["directory"] = None
    model["state_export"]["local_source_receipt_sha256"] = sha(source_raw)
    portable_raw = (json.dumps(model, indent=2) + "\n").encode()
    portable_sha = sha(portable_raw)
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "model_receipt.json").write_bytes(portable_raw)

    phases = []
    prior = None
    total_immutable = 0
    total_program = 0
    for index, (row, scheduled) in enumerate(zip(model["runs"][0], schedule["phases"], strict=True)):
        name = row["phase"]
        if (
            scheduled["index"] != index
            or scheduled["name"] != name
            or scheduled["virtual_sha256"] != abi["sources_sha256"][name + ".mlir"]
            or scheduled["output_sha256"] != row["output_sha256"]
            or scheduled["post_phase_full_vmem_sha256"] != row["full_vmem_sha256"]
            or scheduled["immutable_uploads"] is None
            or row["kernel_cycle_delta32_dbg1"] is None
        ):
            raise ValueError(f"phase {index} differs from source schedule")
        pre_name = f"{index:03d}-{name}-prelaunch.vmem.bin"
        post_name = f"{index:03d}-{name}-postlaunch.vmem.bin"
        prelaunch = checked(args.state_dir / pre_name, VMEM_BYTES, row["prelaunch_full_vmem_sha256"])
        postlaunch = checked(args.state_dir / post_name, VMEM_BYTES, row["full_vmem_sha256"])
        staged = bytearray(prior) if prior is not None else bytearray(VMEM_BYTES)
        uploads = []
        if index == 0:
            if scheduled["immutable_uploads"] or row["immutable_upload_bytes"]:
                raise ValueError("first phase must be wholly initialized")
            upload_specs = [{"byte": 0, "bytes": VMEM_BYTES, "sha256": sha(prelaunch)}]
            upload_kind = "initial_state"
        else:
            upload_specs = sorted(scheduled["immutable_uploads"], key=lambda x: x["byte"])
            upload_kind = "immutable_phase_input"
            if not upload_specs or sum(x["bytes"] for x in upload_specs) != row["immutable_upload_bytes"]:
                raise ValueError(f"phase {index} immutable upload count differs")
        previous_end = -1
        for upload_index, spec in enumerate(upload_specs):
            start = spec["byte"]
            end = start + spec["bytes"]
            if start % 4 or spec["bytes"] % 4 or start <= previous_end or end > VMEM_BYTES:
                raise ValueError(f"phase {index} unsafe immutable upload")
            raw = prelaunch[start:end]
            if sha(raw) != spec["sha256"]:
                raise ValueError(f"phase {index} source weight bytes differ")
            staged[start:end] = raw
            upload_file = f"upload-{index:03d}-{upload_index:03d}.bin"
            (args.out_dir / upload_file).write_bytes(raw)
            uploads.append(
                {
                    "kind": upload_kind,
                    "category": "initial_state" if index == 0 else "weights_in",
                    "byte": start,
                    "bytes": len(raw),
                    "sha256": sha(raw),
                    "file": upload_file,
                }
            )
            previous_end = end - 1
        if bytes(staged) != prelaunch:
            raise ValueError(f"phase {index} staged VMEM cannot derive from previous output and immutable uploads")

        compile_receipt_path = args.compile_dir / name / "receipt.json"
        compile_raw = compile_receipt_path.read_bytes()
        compiled = json.loads(compile_raw)
        program = checked(args.phase_dir / f"{name}.bin", model["program_bytes"][index], row["program_sha256"])
        if (
            sha(program) != model["program_sha256"][index]
            or len(program) > IMEM_LIMIT
            or program != (args.compile_dir / name / "program.bin").read_bytes()
            or compiled.get("mode_flag") != "--atlas-bringup-no-dram"
            or compiled.get("compiler_pass") != PROFILE_PASS
            or compiled.get("compiler_source_revision") != model["atlas_compiler_revision"]
            or compiled.get("virtual_sha256") != scheduled["virtual_sha256"]
            or compiled.get("program_sha256") != sha(program)
            or compiled.get("program_bytes") != len(program)
            or compiled.get("requires_dram") is not False
            or compiled.get("dma_instruction_count") != 0
            or compiled.get("kernel_cycle_profile", {}).get("schema") != PROFILE_WINDOW
            or not 0 < row["kernel_cycle_delta32_dbg1"] <= row["cycles"]
            or row["instret"] <= 0
        ):
            raise ValueError(f"phase {index} compiler or profile evidence differs")
        program_file = f"program-{index:03d}.bin"
        receipt_file = f"compile-receipt-{index:03d}.json"
        expected_file = f"expected-{index:03d}.bin"
        (args.out_dir / program_file).write_bytes(program)
        (args.out_dir / receipt_file).write_bytes(compile_raw)
        (args.out_dir / expected_file).write_bytes(postlaunch)
        phases.append(
            {
                "index": index,
                "name": name,
                "program_file": program_file,
                "program_bytes": len(program),
                "program_sha256": sha(program),
                "compiler_receipt_file": receipt_file,
                "compiler_receipt_bytes": len(compile_raw),
                "compiler_receipt_sha256": sha(compile_raw),
                "expected_file": expected_file,
                "expected_sha256": sha(postlaunch),
                "staged_vmem_sha256": sha(prelaunch),
                "model_profile_cycles": row["kernel_cycle_delta32_dbg1"],
                "model_cycles": row["cycles"],
                "model_instret": row["instret"],
                "uploads": uploads,
            }
        )
        prior = postlaunch
        total_immutable += sum(x["bytes"] for x in uploads if x["kind"] == "immutable_phase_input")
        total_program += len(program)
    if total_immutable != schedule["immutable_weight_upload_bytes_after_initial_stage"]:
        raise ValueError("total immutable uploads differ from source schedule")
    manifest = {
        "schema": "merlin.atlas_connected_board_episode.v1",
        "workload": "smolvla_expert_full_m50n720",
        "source_scope": "pretrained expert layer with synthetic model-ready activation, not full-session quantized chain",
        "mode_flag": "--atlas-bringup-no-dram",
        "profile_flag": "--bringup-profile-kernel-cycles",
        "measurement_window_id": PROFILE_WINDOW,
        "vmem_bytes": VMEM_BYTES,
        "imem_limit_bytes": IMEM_LIMIT,
        "requires_dram": False,
        "dma_bytes": 0,
        "source_abi_sha256": sha(abi_raw),
        "source_manifest_sha256": sha(schedule_raw),
        "model_receipt_sha256": portable_sha,
        "raw_model_receipt_sha256": sha(source_raw),
        "phase_count": len(phases),
        "program_upload_bytes": total_program,
        "later_immutable_input_bytes": total_immutable,
        "initial_debug_state_bytes": VMEM_BYTES,
        "phases": phases,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phases": len(phases),
                "model_receipt_sha256": portable_sha,
                "program_upload_bytes": total_program,
                "later_immutable_input_bytes": total_immutable,
                "max_program_bytes": max(p["program_bytes"] for p in phases),
            }
        )
    )


if __name__ == "__main__":
    main()
