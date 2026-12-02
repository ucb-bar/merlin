#!/usr/bin/env python3
"""Bind a model-qualified expert phase schedule to exact VMEM uploads and one-flag builds."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from atlas_mlir_native.layout import pack_bf16_pair_halves
from generate_expert_connected_k32 import A_BASE, G_BASE, G_OUT_BASE, S_OUT_BASE, U_BASE, U_OUT_BASE, sha
from generate_expert_full_layer_phases import INPUT_M1_BYTE, OUTPUT_BYTE


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("phase-dir", "model-receipt", "activation-fixture", "gate-up-fixture", "down-fixture", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--compile-all", action="store_true", help="rerun all phase images through Merlin's one-flag adapter"
    )
    for name in ("merlin-src", "atlas-bin", "atlas-source", "compile-out"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("output must be fresh")
    if a.compile_all and any(x is None for x in (a.merlin_src, a.atlas_bin, a.atlas_source, a.compile_out)):
        p.error("--compile-all needs Merlin source, Atlas tools/source and a fresh compile output directory")
    if a.compile_all and a.compile_out.exists():
        p.error("compile output must be fresh")
    abi = json.loads((a.phase_dir / "abi.json").read_text())
    model = json.loads(a.model_receipt.read_text())
    if (
        abi["schema"] != "merlin.expert_full_layer_phases.v1"
        or model["schema"] != "merlin.expert_full_layer_bounded_model.v1"
        or model["abi_sha256"] != sha((a.phase_dir / "abi.json").read_bytes())
        or model["virtual_sha256"] != abi["sources_sha256"]
        or model["random_init_seeds"] != [317, 719]
        or model["runs"][0] != model["runs"][1]
    ):
        raise ValueError("phase/model receipt mismatch")
    files = {"activation": a.activation_fixture, "gate_up": a.gate_up_fixture, "down": a.down_fixture}
    data = {}
    for name, path in files.items():
        if sha(path.read_bytes()) != model["source_fixtures"][name]:
            raise ValueError(f"{name} fixture mismatch")
        with np.load(path, allow_pickle=False) as z:
            data[name] = {key: z[key].copy() for key in z.files}
    source = data["activation"]["source_activation_bf16_words"]
    gate = data["gate_up"]["gate_weight_fp8"]
    up = data["gate_up"]["up_weight_fp8"]
    down = data["down"]["weight_fp8"]
    if (
        source.shape != (50, 720)
        or gate.shape != (64, 23, 32, 32)
        or up.shape != gate.shape
        or down.shape != (23, 64, 32, 32)
    ):
        raise ValueError("source fixture geometry mismatch")
    padded = np.zeros((2, 32, 736), dtype=np.uint16)
    padded[0, :, :720] = source[:32]
    padded[1, :18, :720] = source[32:]
    panel = padded.reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()

    def stage(address: int, raw: bytes, purpose: str) -> dict:
        return {"byte": address, "bytes": len(raw), "sha256": sha(raw), "purpose": purpose}

    initial = []
    for m in range(abi["m_blocks"]):
        base = A_BASE * 4 if m == 0 else INPUT_M1_BYTE
        initial.append(
            stage(
                base,
                b"".join(pack_bf16_pair_halves(panel[m, k].astype("<u2").tobytes()) for k in range(23)),
                f"source BF16 activation M block {m}",
            )
        )
    initial.extend(
        (
            stage(G_BASE * 4, gate[0].tobytes(), "immutable gate weight tile 0"),
            stage(U_BASE * 4, up[0].tobytes(), "immutable up weight tile 0"),
        )
    )
    names = []
    phases = []
    sum_weights = 0
    sum_programs = 0
    for m in range(abi["m_blocks"]):
        for k in range(64):
            names.append((m, "producer", k, f"producer_m{m}_k{k:02d}"))
        for n in range(abi["n_tiles"]):
            names.append((m, "down", n, f"down_m{m}_n{n:02d}_k2048"))
    if len(names) != len(model["program_sha256"]) or len(names) != len(model["runs"][0]):
        raise ValueError("model program count differs from phase order")
    if a.compile_all:
        a.compile_out.mkdir(parents=True)
    for i, (m, kind, index, name) in enumerate(names):
        virtual = a.phase_dir / (name + ".mlir")
        source_receipt = a.phase_dir / (name + ".source-receipt.json")
        recorded = json.loads(source_receipt.read_text())
        if (
            sha(virtual.read_bytes()) != abi["sources_sha256"][virtual.name]
            or recorded["virtual_sha256"] != abi["sources_sha256"][virtual.name]
        ):
            raise ValueError(f"source receipt differs for {name}")
        uploads = []
        if kind == "producer" and (index > 0 or m > 0):
            uploads.extend(
                (
                    stage(G_BASE * 4, gate[index].tobytes(), f"immutable gate tile {index}"),
                    stage(U_BASE * 4, up[index].tobytes(), f"immutable up tile {index}"),
                )
            )
        elif kind == "down":
            uploads.append(stage(A_BASE * 4, down[index].tobytes(), f"immutable down N tile {index}"))
        row = model["runs"][0][i]
        if row["phase"] != name or sum(x["bytes"] for x in uploads) != row["immutable_upload_bytes"]:
            raise ValueError(f"model upload count or phase differs for {name}")
        output_byte = S_OUT_BASE * 4 + index * 2048 if kind == "producer" else OUTPUT_BYTE + (m * 23 + index) * 2048
        command = [
            sys.executable,
            "-m",
            "merlin.compile_cli",
            "--atlas-bringup-no-dram",
            "--workload",
            f"smolvla-expert-{name}",
            "--bringup-virtual-ir",
            str(virtual),
            "--bringup-source-receipt",
            str(source_receipt),
            "--bringup-compiler-bin",
            str(a.atlas_bin) if a.atlas_bin else "<atlas-bin>",
            "--bringup-compiler-source",
            str(a.atlas_source) if a.atlas_source else "<atlas-source>",
            "--output",
            str(a.compile_out / name) if a.compile_out else f"<compile-out>/{name}",
            "--run",
            "none",
            "--json",
        ]
        if a.compile_all:
            env = dict(os.environ, PYTHONPATH=str(a.merlin_src) + os.pathsep + os.environ.get("PYTHONPATH", ""))
            result = subprocess.run(command, capture_output=True, text=True, env=env, check=True)
            compiled = json.loads(result.stdout)
            if compiled.get("status") != "compiled" or compiled["program_sha256"] != model["program_sha256"][i]:
                raise ValueError(f"one-flag compiler differs for {name}")
            if len((a.compile_out / name / "program.bin").read_bytes()) != model["program_bytes"][i]:
                raise ValueError(f"one-flag image size differs for {name}")
        phases.append(
            {
                "index": i,
                "name": name,
                "m_block": m,
                "kind": kind,
                "tile": index,
                "virtual_sha256": abi["sources_sha256"][virtual.name],
                "program_sha256": model["program_sha256"][i],
                "program_bytes": model["program_bytes"][i],
                "immutable_uploads": uploads,
                "output_byte": output_byte,
                "output_bytes": 2048,
                "output_sha256": row["output_sha256"],
                "post_phase_full_vmem_sha256": row["full_vmem_sha256"],
                "device_cycles": row["cycles"],
                "instret": row["instret"],
            }
        )
        sum_weights += sum(x["bytes"] for x in uploads)
        sum_programs += model["program_bytes"][i]
    result = {
        "schema": "merlin.expert_full_layer_phase_manifest.v1",
        "mode_flag": "--atlas-bringup-no-dram",
        "compiler_pipeline": "registered --atlas-compile",
        "model_receipt_sha256": sha(a.model_receipt.read_bytes()),
        "source_abi_sha256": sha((a.phase_dir / "abi.json").read_bytes()),
        "m_valid_rows": 32 if abi["m_blocks"] == 1 else 50,
        "n_valid_cols": min(abi["n_tiles"] * 32, 720),
        "imem_limit_bytes": 65536,
        "vmem_bytes": 1048576,
        "requires_dram": False,
        "dma_bytes": 0,
        "activation_pack_e8m0_code": 122,
        "weight_e8m0_code": 116,
        "initial_memory_fill_byte": 205,
        "initial_overlays": "A5 sentinels in gate/up scratch, product slots, and full output buffer, then source BF16 activation and immutable weight tile 0",
        "initial_stages": initial,
        "initial_source_activation_bytes": abi["m_blocks"] * 23 * 2048,
        "initial_immutable_weight_bytes": 2 * 23 * 1024,
        "immutable_weight_upload_bytes_after_initial_stage": sum_weights,
        "program_upload_bytes": sum_programs,
        "device_cycles_excluding_uploads": model["device_cycles_excluding_uploads"],
        "physical_upload_transport_qualified": False,
        "phase_transition": "halt/drain, upload only immutable FP8 weights and next program, reset fetch/control while retaining entire VMEM",
        "one_flag_compile_example_last_phase": command,
        "one_flag_all_images_recompiled": a.compile_all,
        "phases": phases,
    }
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"phases": len(phases), "weight_upload_bytes": sum_weights, "program_upload_bytes": sum_programs}))


if __name__ == "__main__":
    main()
