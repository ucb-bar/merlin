#!/usr/bin/env python3
"""Package exact connected MLP VMEM writes for a sparse board/FireSim loader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copy2

from generate_expert_connected_k32 import G_OUT_BASE, U_OUT_BASE, sha

VMEM_BYTES = 1048576


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state-dir", "phase-dir", "compiled-dir", "model-receipt", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefix-phases", type=int, choices=(2, 66), default=66)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("sparse output directory must be fresh")
    states = json.loads((args.state_dir / "manifest.json").read_text())
    abi = json.loads((args.phase_dir / "abi.json").read_text())
    compiled = json.loads((args.compiled_dir / "manifest.json").read_text())
    model = json.loads(args.model_receipt.read_text())
    if (
        states.get("schema") != "merlin.smolvla_quantized_chain_mlp_full_vmem_states.v1"
        or states.get("vmem_bytes_per_image") != VMEM_BYTES
        or model.get("initial_vmem_fill_byte") != 0
        or states["source_abi_sha256"] != sha((args.phase_dir / "abi.json").read_bytes())
        or states["compiled_manifest_sha256"] != sha((args.compiled_dir / "manifest.json").read_bytes())
        or model["source_abi_sha256"] != states["source_abi_sha256"]
        or model["compiled_manifest_sha256"] != states["compiled_manifest_sha256"]
        or compiled["phase_names"] != abi["phase_names"]
        or not abi["resident_activation_prepack"]
        or len(abi["phase_names"]) != 66
        or len(states["phase_states"]) != 66
        or len(model["runs"][0]) != 66
        or model["runs"][0] != model["runs"][1]
        or model["requires_dram"]
        or model["dma_instruction_count"]
    ):
        raise ValueError("state, compiler, or sparse-zero model binding differs")

    args.out_dir.mkdir(parents=True)
    for subdir in ("writes", "expected", "programs"):
        (args.out_dir / subdir).mkdir()
    previous_post = bytearray(VMEM_BYTES)
    phases = []
    for index, name in enumerate(abi["phase_names"][: args.prefix_phases]):
        state = states["phase_states"][index]
        sample = model["runs"][0][index]
        pre = (args.state_dir / state["prelaunch_path"]).read_bytes()
        post = (args.state_dir / state["postlaunch_path"]).read_bytes()
        program = args.compiled_dir / name / "program.bin"
        if (
            name != state["phase"]
            or name != sample["phase"]
            or len(pre) != VMEM_BYTES
            or len(post) != VMEM_BYTES
            or sha(pre) != state["prelaunch_sha256"]
            or state["prelaunch_sha256"] != sample["prelaunch_full_vmem_sha256"]
            or sha(post) != state["postlaunch_sha256"]
            or state["postlaunch_sha256"] != sample["full_vmem_sha256"]
            or sha(program.read_bytes()) != sample["program_sha256"]
            or sample["program_sha256"] != compiled["images"][name]["program_sha256"]
            or len(program.read_bytes()) > abi["practical_imem_limit_bytes"]
        ):
            raise ValueError(f"phase {index} state or program differs")

        stage = index - 1
        spans: list[tuple[str, int, int]] = []
        if index == 0:
            spans = [
                ("activation_bf16", abi["input_base_byte"], 23 * 2048),
                ("gate_weights_fp8", abi["gate_weight_upload_base_byte"], 23 * 1024),
                ("up_weights_fp8", abi["up_weight_upload_base_byte"], 23 * 1024),
                ("gate_output_sentinel", G_OUT_BASE * 4, 2048),
                ("up_output_sentinel", U_OUT_BASE * 4, 2048),
                ("product_sentinel", abi["product_base_byte"], 64 * 2048),
                ("down_output_sentinel", abi["output_base_byte"], 2048),
                (
                    "resident_activation_cache_sentinel",
                    abi["activation_fp8_cache_base_byte"],
                    abi["activation_fp8_cache_end_exclusive"] - abi["activation_fp8_cache_base_byte"],
                ),
            ]
        elif 0 < stage < 64:
            spans = [
                ("gate_weights_fp8", abi["gate_weight_upload_base_byte"], 23 * 1024),
                ("up_weights_fp8", abi["up_weight_upload_base_byte"], 23 * 1024),
            ]
        elif stage == 64:
            spans = [("down_weights_fp8", abi["down_weight_upload_base_byte"], 64 * 1024)]
        staged = bytearray(previous_post)
        writes = []
        for label, begin, size in spans:
            if begin < 0 or size <= 0 or begin + size > VMEM_BYTES:
                raise ValueError(f"phase {name} write outside VMEM")
            raw = pre[begin : begin + size]
            staged[begin : begin + size] = raw
            path = Path("writes") / f"{index:03d}_{name}_{label}.bin"
            (args.out_dir / path).write_bytes(raw)
            writes.append(
                {"label": label, "physical_address": begin, "bytes": size, "file": path.as_posix(), "sha256": sha(raw)}
            )
        if staged != pre:
            first = next(i for i, (left, right) in enumerate(zip(staged, pre, strict=True)) if left != right)
            raise ValueError(f"phase {name} missing sparse upload at {first:#x}")
        if stage < 0:
            begin, size = abi["activation_fp8_cache_base_byte"], 23 * 1024
        elif stage < 64:
            begin, size = abi["product_base_byte"] + stage * 2048, 2048
        else:
            begin, size = abi["output_base_byte"], 2048
        expected = post[begin : begin + size]
        if sha(expected) != sample["output_sha256"]:
            raise ValueError(f"phase {name} expected output differs")
        expected_path = Path("expected") / f"{index:03d}_{name}.bin"
        (args.out_dir / expected_path).write_bytes(expected)
        program_path = Path("programs") / f"{index:03d}_{name}.bin"
        copy2(program, args.out_dir / program_path)
        phases.append(
            {
                "phase": name,
                "program": program_path.as_posix(),
                "program_sha256": sample["program_sha256"],
                "program_bytes": len(program.read_bytes()),
                "writes": writes,
                "prelaunch_full_vmem_sha256": state["prelaunch_sha256"],
                "target_cycles_dbg1_model": sample["target_cycles_dbg1"],
                "instret_model": sample["instret"],
                "expected_output": {
                    "physical_address": begin,
                    "bytes": size,
                    "file": expected_path.as_posix(),
                    "sha256": sha(expected),
                },
                "postlaunch_full_vmem_sha256": state["postlaunch_sha256"],
            }
        )
        previous_post = bytearray(post)
    target_cycles = sum(phase["target_cycles_dbg1_model"] for phase in phases)
    source_useful_macs = min(args.prefix_phases - 1, 64) * 2 * 32 * 32 * 720
    if args.prefix_phases == 66:
        source_useful_macs += 32 * 32 * 2048
    package = {
        "schema": "merlin.smolvla_quantized_chain_mlp_sparse_loader.v1",
        "workload_scope": "diagnostic",
        "diagnostic_kind": "connected_source_tile" if args.prefix_phases == 66 else "connected_source_prefix",
        "complete_connected_tile": args.prefix_phases == 66,
        "initial_vmem_fill_byte": 0,
        "vmem_capacity_bytes": VMEM_BYTES,
        "imem_capacity_bytes": abi["practical_imem_limit_bytes"],
        "source_fixture_sha256": abi["source_fixture_sha256"],
        "quantization_id": abi["quantization_id"],
        "source_abi_sha256": states["source_abi_sha256"],
        "compiled_manifest_sha256": states["compiled_manifest_sha256"],
        "model_receipt_sha256": sha(args.model_receipt.read_bytes()),
        "measurement_window_id": "atlas.dbg1_c00_delta32.v1_per_phase",
        "memory_path_id": "npu_model.pinned_74982e7c_vmem_only.v1",
        "target_cycles_sum_dbg1_model_excluding_uploads": target_cycles,
        "source_useful_mac_count": source_useful_macs,
        "peak_basis": "structural_nominal",
        "source_useful_mxu0_peak_fraction_model": source_useful_macs / (1024 * target_cycles),
        "requires_dram": False,
        "dma_instruction_count": 0,
        "phases": phases,
    }
    if args.prefix_phases == 66 and (
        target_cycles != model["target_cycles_sum_excluding_uploads"]
        or source_useful_macs != model["source_useful_mac_count"]
    ):
        raise ValueError("full connected tile aggregate differs from model")
    (args.out_dir / "manifest.json").write_text(json.dumps(package, indent=2) + "\n")
    print(json.dumps({"phases": len(phases), "write_bytes": sum(w["bytes"] for p in phases for w in p["writes"])}))


if __name__ == "__main__":
    main()
