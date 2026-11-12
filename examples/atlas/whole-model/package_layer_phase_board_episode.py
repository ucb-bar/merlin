#!/usr/bin/env python3
"""Package an exact two-seed layer phase sequence for a guarded no-DRAM board episode.

The package binds the source phase ABI, compiler manifest and receipts, the
two-seed npu_model receipt, and the exported seed-317 full-VMEM states. Every
staged image must equal the preceding exact output plus the declared
host uploads. A ``board_staging`` upload may carry device-computed bytes only
when each byte equals a named earlier phase's exact (board-verified) output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

VMEM_BYTES = 1048576
IMEM_LIMIT = 65536
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
ABI_SCHEMA = "merlin.atlas_layer_phase_sequence.v1"
COMPILED_SCHEMA = "merlin.atlas_layer_phase_sequence_compiled.v1"
STATE_SCHEMA = "merlin.atlas_layer_phase_sequence_full_vmem_states.v1"
MODEL_SCHEMA = "merlin.atlas_layer_phase_sequence_model.v1"
COMPILER_PASS = "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+\Z")
UPLOAD_CATEGORIES = {"weights_in", "activation_in", "unclassified_input", "board_staging"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, digest: str, size: int | None = None) -> bytes:
    data = path.read_bytes()
    if sha(data) != digest or (size is not None and len(data) != size):
        raise ValueError(f"size or SHA-256 differs: {path.name}")
    return data


def check_board_staging(out_dir: Path, phases: list[dict], index: int, uploads: list[dict], prelaunch: bytes) -> None:
    """A board_staging upload must restore, byte for byte, outputs of earlier phases of this package."""
    for upload in uploads:
        if (upload["category"] == "board_staging") != ("source" in upload):
            raise ValueError(f"phase {index} board staging lacks provenance or names it on another category")
        covered = 0
        for segment in upload.get("source", []):
            source = segment["source_phase_index"]
            offset, size, byte = segment["offset"], segment["bytes"], segment["source_byte"]
            if not 0 <= source < index or offset != covered or size <= 0:
                raise ValueError(f"phase {index} board staging segment is out of order or forward")
            expected = (out_dir / phases[source]["expected_file"]).read_bytes()[byte : byte + size]
            start = upload["byte"] + offset
            if expected != prelaunch[start : start + size]:
                raise ValueError(f"phase {index} board staging differs from phase {source} verified output")
            covered += size
        if "source" in upload and covered != upload["bytes"]:
            raise ValueError(f"phase {index} board staging provenance does not cover the upload")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-dir", type=Path, required=True)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")

    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    compiled_raw = (args.compiled_dir / "manifest.json").read_bytes()
    state_raw = (args.state_dir / "manifest.json").read_bytes()
    model_raw = args.model_receipt.read_bytes()
    abi, compiled, state, model = (json.loads(raw) for raw in (abi_raw, compiled_raw, state_raw, model_raw))
    names = abi.get("phase_names", [])
    runs = model.get("runs", [])
    if (
        abi.get("schema") != ABI_SCHEMA
        or compiled.get("schema") != COMPILED_SCHEMA
        or state.get("schema") != STATE_SCHEMA
        or model.get("schema") != MODEL_SCHEMA
        or not SAFE_NAME.fullmatch(str(abi.get("layer_type", "")))
        or model.get("layer_type") != abi["layer_type"]
        or model.get("model_source", {}).get("revision") != MODEL_REVISION
        or model.get("measurement_window_id") != "atlas.dbg1_c00_delta32.v1_per_phase"
        or model.get("random_init_seeds") != [317, 719]
        or len(runs) != 2
        or runs[0] != runs[1]
        or not names
        or len(set(names)) != len(names)
        or not all(SAFE_NAME.fullmatch(name) for name in names)
        or [row["phase"] for row in runs[0]] != names
        or compiled.get("phase_names") != names
        or [row["phase"] for row in state.get("phase_states", [])] != names
        or model.get("board_runs") != 0
        or model.get("requires_dram") is not False
        or model.get("dma_instruction_count") != 0
        or abi.get("requires_dram") is not False
        or abi.get("dma_bytes") != 0
        or model.get("quantization_id") != abi.get("quantization_id")
        or compiled.get("quantization_id") != abi.get("quantization_id")
        or model.get("source_abi_sha256") != sha(abi_raw)
        or model.get("compiled_manifest_sha256") != sha(compiled_raw)
        or compiled.get("source_abi_sha256") != sha(abi_raw)
        or state.get("source_abi_sha256") != sha(abi_raw)
        or state.get("compiled_manifest_sha256") != sha(compiled_raw)
        or state.get("seed") != 317
        or state.get("vmem_bytes_per_image") != VMEM_BYTES
    ):
        raise ValueError("source, compiler, exact state, or two-seed layer receipt differs")

    args.out_dir.mkdir(parents=True)
    for filename, raw in (
        ("source_abi.json", abi_raw),
        ("compiled_manifest.json", compiled_raw),
        ("state_manifest.json", state_raw),
        ("model_receipt.json", model_raw),
    ):
        (args.out_dir / filename).write_bytes(raw)

    phases = []
    prior = None
    for index, name in enumerate(names):
        row = runs[0][index]
        state_row = state["phase_states"][index]
        image = compiled["images"][name]
        if (
            row["program_sha256"] != image["program_sha256"]
            or row["program_sha256"] != state_row["program_sha256"]
            or row["program_sha256"] != model["program_sha256"][index]
            or image["program_bytes"] != model["program_bytes"][index]
            or row["prelaunch_full_vmem_sha256"] != state_row["prelaunch_sha256"]
            or row["full_vmem_sha256"] != state_row["postlaunch_sha256"]
        ):
            raise ValueError(f"phase {index} model, program, or state manifest differs")
        prelaunch = checked(args.state_dir / state_row["prelaunch_path"], state_row["prelaunch_sha256"], VMEM_BYTES)
        postlaunch = checked(args.state_dir / state_row["postlaunch_path"], state_row["postlaunch_sha256"], VMEM_BYTES)
        program = checked(args.compiled_dir / name / "program.bin", image["program_sha256"], image["program_bytes"])
        compiler_raw = checked(args.compiled_dir / name / "receipt.json", image["compile_receipt_sha256"])
        compiler = json.loads(compiler_raw)
        source_raw = checked(
            args.phase_dir / f"{name}.source-receipt.json", abi["source_receipt_sha256_by_phase"][name]
        )
        source = json.loads(source_raw)
        if (
            len(program) > IMEM_LIMIT
            or compiler.get("program_sha256") != sha(program)
            or compiler.get("program_bytes") != len(program)
            or compiler.get("source_receipt_sha256") != sha(source_raw)
            or compiler.get("virtual_sha256") != source.get("virtual_sha256")
            or compiler.get("virtual_sha256") != abi["sources_sha256"][name + ".mlir"]
            or compiler.get("mode_flag") != "--atlas-bringup-no-dram"
            or compiler.get("compiler_pass") != COMPILER_PASS
            or compiler.get("requires_dram") is not False
            or compiler.get("dma_instruction_count") != 0
            or compiler.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
            or source.get("quantization_id") != abi["quantization_id"]
        ):
            raise ValueError(f"phase {index} compiler or source receipt differs")

        if index == 0:
            if row["uploads"]:
                raise ValueError("the first phase is staged by the full initial image")
            spans = [(0, VMEM_BYTES, "initial_state", "initial_state", None)]
        else:
            spans = [
                (upload["byte"], upload["bytes"], "immutable_phase_input", upload["category"], upload["sha256"])
                for upload in row["uploads"]
            ]
            check_board_staging(args.out_dir, phases, index, row["uploads"], prelaunch)
        staged = bytearray(prior) if prior is not None else bytearray(VMEM_BYTES)
        uploads = []
        end = -1
        for upload_index, (start, size, kind, category, digest) in enumerate(spans):
            if (
                start % 4
                or size % 4
                or size <= 0
                or start <= end
                or start + size > VMEM_BYTES
                or (index and category not in UPLOAD_CATEGORIES)
            ):
                raise ValueError(f"phase {index} upload is unaligned, overlapping, or outside VMEM")
            end = start + size - 1
            raw = prelaunch[start : start + size]
            if digest is not None and sha(raw) != digest:
                raise ValueError(f"phase {index} upload differs from model receipt")
            staged[start : start + size] = raw
            upload_file = f"upload-{index:03d}-{upload_index:03d}.bin"
            (args.out_dir / upload_file).write_bytes(raw)
            uploads.append(
                {
                    "kind": kind,
                    "category": category,
                    "byte": start,
                    "bytes": size,
                    "sha256": sha(raw),
                    "file": upload_file,
                }
            )
            if index and "source" in row["uploads"][upload_index]:
                uploads[-1]["source"] = row["uploads"][upload_index]["source"]
        if bytes(staged) != prelaunch:
            raise ValueError(f"phase {index} staged state is not previous output plus immutable uploads")
        program_file = f"program-{index:03d}.bin"
        expected_file = f"expected-{index:03d}.bin"
        compiler_file = f"compile-receipt-{index:03d}.json"
        source_file = f"source-receipt-{index:03d}.json"
        for filename, raw in (
            (program_file, program),
            (expected_file, postlaunch),
            (compiler_file, compiler_raw),
            (source_file, source_raw),
        ):
            (args.out_dir / filename).write_bytes(raw)
        phases.append(
            {
                "index": index,
                "name": name,
                "program_file": program_file,
                "program_bytes": len(program),
                "program_sha256": sha(program),
                "compiler_receipt_file": compiler_file,
                "compiler_receipt_bytes": len(compiler_raw),
                "compiler_receipt_sha256": sha(compiler_raw),
                "source_receipt_file": source_file,
                "source_receipt_bytes": len(source_raw),
                "source_receipt_sha256": sha(source_raw),
                "expected_file": expected_file,
                "expected_sha256": sha(postlaunch),
                "staged_vmem_sha256": sha(prelaunch),
                "model_profile_cycles": row["target_cycles_dbg1"],
                "model_cycles": row["program_cycles"],
                "model_instret": row["instret"],
                "uploads": uploads,
            }
        )
        prior = postlaunch

    manifest = {
        "schema": "merlin.atlas_connected_board_episode.v1",
        "workload": f"{abi['layer_type']}_layer_sequence",
        "layer_type": abi["layer_type"],
        "quantization_id": model["quantization_id"],
        "mode_flag": "--atlas-bringup-no-dram",
        "profile_flag": "--bringup-profile-kernel-cycles",
        "vmem_bytes": VMEM_BYTES,
        "imem_limit_bytes": IMEM_LIMIT,
        "requires_dram": False,
        "dma_bytes": 0,
        "phase_count": len(phases),
        "model_receipt_sha256": sha(model_raw),
        "source_abi_bytes": len(abi_raw),
        "source_abi_sha256": sha(abi_raw),
        "compiled_manifest_bytes": len(compiled_raw),
        "compiled_manifest_sha256": sha(compiled_raw),
        "state_manifest_bytes": len(state_raw),
        "state_manifest_sha256": sha(state_raw),
        "phases": phases,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phase_count": len(phases),
                "model_dbg1_sum": sum(p["model_profile_cycles"] for p in phases),
                "model_instret_sum": sum(p["model_instret"] for p in phases),
                "max_program_bytes": max(p["program_bytes"] for p in phases),
                "last_postlaunch_sha256": phases[-1]["expected_sha256"],
                "total_immutable_upload_bytes": sum(
                    u["bytes"] for p in phases for u in p["uploads"] if u["kind"] != "initial_state"
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
