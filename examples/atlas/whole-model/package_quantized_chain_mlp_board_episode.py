#!/usr/bin/env python3
"""Package exact connected TorchAO-chain MLP model states for guarded SoC runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

VMEM_BYTES = 1048576
IMEM_LIMIT = 65536
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, digest: str, size: int | None = None) -> bytes:
    data = path.read_bytes()
    if sha(data) != digest or (size is not None and len(data) != size):
        raise ValueError(f"size or SHA-256 differs: {path.name}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")

    abi_raw = (args.fixture_dir / "phase_sources/abi.json").read_bytes()
    compiled_raw = (args.fixture_dir / "phase_compiled/manifest.json").read_bytes()
    state_raw = (args.state_dir / "manifest.json").read_bytes()
    model_raw = args.model_receipt.read_bytes()
    abi = json.loads(abi_raw)
    compiled = json.loads(compiled_raw)
    state = json.loads(state_raw)
    model = json.loads(model_raw)
    names = abi.get("phase_names", [])
    runs = model.get("runs", [])
    resident_prepack = abi.get("resident_activation_prepack", False)
    expected_names = (
        (["prepack_m0_activation"] if resident_prepack else [])
        + [f"producer_m0_k{k:02d}" for k in range(64)]
        + ["down_m0_n00_k2048"]
    )
    phase_count = len(expected_names)
    if (
        abi.get("schema") != "merlin.smolvla_quantized_chain_mlp_connected_tile.v1"
        or compiled.get("schema") != "merlin.smolvla_quantized_chain_mlp_compiled_tile.v1"
        or state.get("schema") != "merlin.smolvla_quantized_chain_mlp_full_vmem_states.v1"
        or model.get("schema") != "merlin.smolvla_quantized_chain_mlp_connected_tile_model.v1"
        or model.get("model_source", {}).get("revision") != MODEL_REVISION
        or model.get("measurement_window_id") != "atlas.dbg1_c00_delta32.v1_per_phase"
        or model.get("random_init_seeds") != [317, 719]
        or len(runs) != 2
        or runs[0] != runs[1]
        or names != expected_names
        or phase_count not in (65, 66)
        or len(runs[0]) != phase_count
        or compiled.get("phase_names") != names
        or len(state.get("phase_states", [])) != phase_count
        or model.get("board_runs") != 0
        or model.get("requires_dram") is not False
        or model.get("dma_instruction_count") != 0
        or abi.get("requires_dram") is not False
        or abi.get("dma_bytes") != 0
        or model.get("quantization_id") != abi.get("quantization_id")
        or model.get("source_abi_sha256") != sha(abi_raw)
        or model.get("compiled_manifest_sha256") != sha(compiled_raw)
        or state.get("source_abi_sha256") != sha(abi_raw)
        or state.get("compiled_manifest_sha256") != sha(compiled_raw)
        or state.get("seed") != 317
        or state.get("vmem_bytes_per_image") != VMEM_BYTES
    ):
        raise ValueError("source, compiler, exact state, or two-seed MLP receipt differs")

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
            row["phase"] != name
            or state_row["phase"] != name
            or row["program_sha256"] != image["program_sha256"]
            or row["program_sha256"] != state_row["program_sha256"]
            or row["program_sha256"] != model["program_sha256"][index]
            or image["program_bytes"] != model["program_bytes"][index]
            or row["prelaunch_full_vmem_sha256"] != state_row["prelaunch_sha256"]
            or row["full_vmem_sha256"] != state_row["postlaunch_sha256"]
        ):
            raise ValueError(f"phase {index} model, program, or state manifest differs")
        prelaunch = checked(args.state_dir / state_row["prelaunch_path"], state_row["prelaunch_sha256"], VMEM_BYTES)
        postlaunch = checked(args.state_dir / state_row["postlaunch_path"], state_row["postlaunch_sha256"], VMEM_BYTES)
        program = checked(
            args.fixture_dir / "phase_compiled" / name / "program.bin",
            image["program_sha256"],
            image["program_bytes"],
        )
        compiler_raw = checked(
            args.fixture_dir / "phase_compiled" / name / "receipt.json", image["compile_receipt_sha256"]
        )
        compiler = json.loads(compiler_raw)
        source_raw = checked(
            args.fixture_dir / "phase_sources" / f"{name}.source-receipt.json",
            abi["source_receipt_sha256_by_phase"][name],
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
            or compiler.get("compiler_pass")
            != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
            or compiler.get("requires_dram") is not False
            or compiler.get("dma_instruction_count") != 0
            or compiler.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
        ):
            raise ValueError(f"phase {index} compiler or source receipt differs")

        uploads = []
        stage = index - int(resident_prepack)
        if index == 0:
            spans = [(0, VMEM_BYTES, "initial_state", "initial_state")]
        elif stage == 0:
            spans = []
        elif 0 < stage < 64:
            spans = [
                (
                    abi["gate_weight_upload_base_byte"],
                    2 * 23 * 1024,
                    "immutable_phase_input",
                    "weights_in",
                )
            ]
        elif stage == 64:
            spans = [
                (
                    abi["down_weight_upload_base_byte"],
                    64 * 1024,
                    "immutable_phase_input",
                    "weights_in",
                )
            ]
        else:
            raise ValueError(f"unexpected phase {index} upload stage")
        staged = bytearray(prior) if prior is not None else bytearray(VMEM_BYTES)
        for upload_index, (start, size, kind, category) in enumerate(spans):
            if start % 4 or size % 4 or start + size > VMEM_BYTES:
                raise ValueError(f"phase {index} upload exceeds aligned VMEM")
            raw = prelaunch[start : start + size]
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
        if bytes(staged) != prelaunch:
            raise ValueError(f"phase {index} staged state is not previous output plus immutable weights")
        if row["immutable_upload_bytes"] != (0 if index == 0 else sum(u["bytes"] for u in uploads)):
            raise ValueError(f"phase {index} model immutable upload byte count differs")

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
        "workload": (
            "smolvla_quantized_chain_mlp_m0n0_weight_prefetch"
            if abi.get("prefetch_up_weight", False)
            else "smolvla_quantized_chain_mlp_m0n0_resident_interleaved"
            if resident_prepack
            else "smolvla_quantized_chain_mlp_m0n0"
        ),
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
                "first_prelaunch_sha256": phases[0]["staged_vmem_sha256"],
                "last_postlaunch_sha256": phases[-1]["expected_sha256"],
                "total_immutable_weight_bytes": sum(
                    u["bytes"] for p in phases for u in p["uploads"] if u["kind"] != "initial_state"
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
