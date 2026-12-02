#!/usr/bin/env python3
"""Validate a connected Atlas board package and emit a guarded OpenOCD episode."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

VMEM_BASE = 0x20000000
IMEM_BASE = 0x00020000
VMEM_BYTES = 1048576
IMEM_LIMIT = 65536
SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+\Z")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def asset(package: Path, name: str, size: int, digest: str) -> bytes:
    if not SAFE_NAME.fullmatch(name):
        raise ValueError(f"unsafe package filename: {name}")
    data = (package / name).read_bytes()
    if len(data) != size or sha(data) != digest:
        raise ValueError(f"asset bytes or SHA-256 differ: {name}")
    return data


def validate(package: Path, count: int) -> tuple[dict, list[dict]]:
    manifest = json.loads((package / "manifest.json").read_text())
    if (
        manifest.get("schema") != "merlin.atlas_connected_board_episode.v1"
        or not SAFE_NAME.fullmatch(str(manifest.get("workload", "")))
        or manifest.get("mode_flag") != "--atlas-bringup-no-dram"
        or manifest.get("profile_flag") != "--bringup-profile-kernel-cycles"
        or manifest.get("vmem_bytes") != VMEM_BYTES
        or manifest.get("imem_limit_bytes") != IMEM_LIMIT
        or manifest.get("requires_dram") is not False
        or manifest.get("dma_bytes") != 0
        or len(manifest.get("phases", [])) != manifest.get("phase_count")
        or not 1 <= count <= manifest["phase_count"]
    ):
        raise ValueError("manifest is not an admitted profiled no-DRAM episode")
    phases = manifest["phases"][:count]
    if not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("model_receipt_sha256", ""))):
        raise ValueError("model receipt SHA-256 is absent")
    model_receipt = (package / "model_receipt.json").read_bytes()
    if sha(model_receipt) != manifest["model_receipt_sha256"]:
        raise ValueError("model receipt differs from episode manifest")
    model = json.loads(model_receipt)
    expert_model = model.get("schema") == "merlin.expert_full_layer_bounded_model.v1"
    gate_model = model.get("schema") == "merlin.smolvla_gate_m64n128_mixed_virtual_compiled_model.v1"
    mlp_model = model.get("schema") == "merlin.smolvla_quantized_chain_mlp_connected_tile_model.v1"
    layer_model = model.get("schema") == "merlin.atlas_layer_phase_sequence_model.v1"
    if expert_model:
        runs = model.get("runs")
        if (
            model.get("model_source", {}).get("revision") != "74982e7c68bd28ba6505b4df37290f198102ccce"
            or model.get("measurement_window_id") != "atlas.dbg1_c00_delta32.v1"
            or model.get("random_init_seeds") != [317, 719]
            or not isinstance(runs, list)
            or len(runs) != 2
            or runs[0] != runs[1]
            or len(runs[0]) != manifest["phase_count"]
            or model.get("board_runs") != 0
            or model.get("requires_dram") is not False
            or model.get("dma_instruction_count") != 0
            or model.get("abi_sha256") != manifest.get("source_abi_sha256")
            or len(model.get("program_sha256", [])) != manifest["phase_count"]
        ):
            raise ValueError("model receipt is not the profiled pinned expert chain")
    elif gate_model:
        samples = model.get("samples", [])
        if (
            manifest["phase_count"] != 1
            or model.get("model_source", {}).get("revision") != "74982e7c68bd28ba6505b4df37290f198102ccce"
            or model.get("measurement_window_id") != "atlas.dbg1_c00_delta32.v1"
            or model.get("random_init_seeds") != [317, 719]
            or len(samples) != 2
            or samples[0] != samples[1]
            or model.get("board_runs") != 0
            or model.get("requires_dram") is not False
            or model.get("dma_bytes") != 0
            or model.get("quantized_chain_activation") is not True
            or model.get("quantization_id") != manifest.get("quantization_id")
        ):
            raise ValueError("model receipt is not the exact profiled quantized-chain gate")
        paired_raw = asset(
            package, "paired_manifest.json", manifest["paired_manifest_bytes"], manifest["paired_manifest_sha256"]
        )
        paired = json.loads(paired_raw)
        sparse_raw = asset(
            package, "sparse_manifest.json", manifest["sparse_manifest_bytes"], manifest["sparse_manifest_sha256"]
        )
        sparse = json.loads(sparse_raw)
        variant = manifest.get("gate_variant")
        paired_row = paired.get("models", {}).get(variant, {})
        if (
            paired.get("schema") != "merlin.quantized_chain_gate_paired_full_vmem.v1"
            or paired.get("measurement_window_id") != "atlas.dbg1_c00_delta32.v1"
            or paired.get("bytes_per_image") != VMEM_BYTES
            or paired.get("board_runs") != 0
            or paired_row.get("model_receipt_sha256") != manifest["model_receipt_sha256"]
            or paired_row.get("program_sha256") != model["program_sha256"]
            or paired_row.get("target_cycles_dbg1") != model["target_cycles"]
            or sparse.get("schema") != "merlin.atlas_sparse_resident_loader.v1"
            or sparse.get("quantization_id") != model["quantization_id"]
            or sparse.get("program_sha256") != model["program_sha256"]
            or sparse.get("board_runs") != 0
        ):
            raise ValueError("paired state or sparse compiler inputs differ from gate model")
    elif mlp_model or layer_model:
        abi_schema, compiled_schema, state_schema, window = (
            (
                "merlin.atlas_layer_phase_sequence.v1",
                "merlin.atlas_layer_phase_sequence_compiled.v1",
                "merlin.atlas_layer_phase_sequence_full_vmem_states.v1",
                "atlas.dbg1_c00_delta32.v1_per_phase",
            )
            if layer_model
            else (
                "merlin.smolvla_quantized_chain_mlp_connected_tile.v1",
                "merlin.smolvla_quantized_chain_mlp_compiled_tile.v1",
                "merlin.smolvla_quantized_chain_mlp_full_vmem_states.v1",
                "atlas.dbg1_c00_delta32.v1_per_phase",
            )
        )
        abi = json.loads(asset(package, "source_abi.json", manifest["source_abi_bytes"], manifest["source_abi_sha256"]))
        compiled_manifest = json.loads(
            asset(
                package,
                "compiled_manifest.json",
                manifest["compiled_manifest_bytes"],
                manifest["compiled_manifest_sha256"],
            )
        )
        state_manifest = json.loads(
            asset(package, "state_manifest.json", manifest["state_manifest_bytes"], manifest["state_manifest_sha256"])
        )
        runs = model.get("runs", [])
        if (
            model.get("model_source", {}).get("revision") != "74982e7c68bd28ba6505b4df37290f198102ccce"
            or model.get("measurement_window_id") != window
            or model.get("random_init_seeds") != [317, 719]
            or len(runs) != 2
            or runs[0] != runs[1]
            or len(runs[0]) != manifest["phase_count"]
            or model.get("board_runs") != 0
            or model.get("requires_dram") is not False
            or model.get("dma_instruction_count") != 0
            or model.get("quantization_id") != manifest.get("quantization_id")
            or model.get("source_abi_sha256") != manifest["source_abi_sha256"]
            or model.get("compiled_manifest_sha256") != manifest["compiled_manifest_sha256"]
            or abi.get("schema") != abi_schema
            or compiled_manifest.get("schema") != compiled_schema
            or state_manifest.get("schema") != state_schema
            or (layer_model and model.get("layer_type") != abi.get("layer_type"))
            or state_manifest.get("seed") != 317
            or state_manifest.get("vmem_bytes_per_image") != VMEM_BYTES
            or state_manifest.get("source_abi_sha256") != manifest["source_abi_sha256"]
            or state_manifest.get("compiled_manifest_sha256") != manifest["compiled_manifest_sha256"]
            or abi.get("phase_names") != compiled_manifest.get("phase_names")
            or len(abi.get("phase_names", [])) != manifest["phase_count"]
            or len(state_manifest.get("phase_states", [])) != manifest["phase_count"]
            or len(model.get("program_sha256", [])) != manifest["phase_count"]
        ):
            raise ValueError("model receipt is not the pinned connected true-chain MLP tile")
    elif (
        model.get("model_revision") != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or model.get("mode_flag") != "--atlas-bringup-no-dram"
        or model.get("compiler_pass") != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
        or model.get("board_runs") != 0
    ):
        raise ValueError("model receipt is not the profiled pinned no-DRAM chain")
    prior = None
    for index, phase in enumerate(phases):
        if (
            phase["index"] != index
            or not SAFE_NAME.fullmatch(str(phase.get("name", "")))
            or type(phase["program_bytes"]) is not int
            or not 0 < phase["program_bytes"] <= IMEM_LIMIT
        ):
            raise ValueError(f"phase {index} index or IMEM limit differs")
        asset(package, phase["program_file"], phase["program_bytes"], phase["program_sha256"])
        expected = asset(package, phase["expected_file"], VMEM_BYTES, phase["expected_sha256"])
        if expert_model:
            modeled = model["runs"][0][index]
            receipt_raw = asset(
                package,
                phase["compiler_receipt_file"],
                phase["compiler_receipt_bytes"],
                phase["compiler_receipt_sha256"],
            )
            compiled = json.loads(receipt_raw)
            if (
                phase["program_sha256"] != model["program_sha256"][index]
                or phase["program_bytes"] != model["program_bytes"][index]
                or phase["name"] != modeled["phase"]
                or phase["expected_sha256"] != modeled["full_vmem_sha256"]
                or phase["staged_vmem_sha256"] != modeled["prelaunch_full_vmem_sha256"]
                or phase["model_profile_cycles"] != modeled["kernel_cycle_delta32_dbg1"]
                or phase["model_instret"] != modeled["instret"]
                or compiled.get("mode_flag") != "--atlas-bringup-no-dram"
                or compiled.get("compiler_pass")
                != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
                or compiled.get("compiler_source_revision") != model["atlas_compiler_revision"]
                or compiled.get("program_sha256") != phase["program_sha256"]
                or compiled.get("program_bytes") != phase["program_bytes"]
                or compiled.get("virtual_sha256") != model["virtual_sha256"][phase["name"] + ".mlir"]
                or compiled.get("requires_dram") is not False
                or compiled.get("dma_instruction_count") != 0
                or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
            ):
                raise ValueError(f"phase {index} differs from expert model or compiler receipt")
        if gate_model:
            sample = model["samples"][0]
            compile_raw = asset(
                package,
                phase["compiler_receipt_file"],
                phase["compiler_receipt_bytes"],
                phase["compiler_receipt_sha256"],
            )
            compiled = json.loads(compile_raw)
            paired_row = paired["models"][manifest["gate_variant"]]
            input_regions = sparse.get("input_regions", [])
            output_region = sparse.get("expected_output_region", {})
            prelaunch = (package / phase["uploads"][0]["file"]).read_bytes()
            if (
                phase["program_sha256"] != model["program_sha256"]
                or phase["program_sha256"] != compiled.get("program_sha256")
                or phase["program_bytes"] != compiled.get("program_bytes")
                or phase["compiler_receipt_sha256"] != model["compiler_receipt_sha256"]
                or compiled.get("mode_flag") != "--atlas-bringup-no-dram"
                or compiled.get("compiler_pass")
                != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
                or compiled.get("requires_dram") is not False
                or compiled.get("dma_instruction_count") != 0
                or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
                or phase["staged_vmem_sha256"] != paired["prelaunch_sha256"]
                or phase["staged_vmem_sha256"] != sample["prelaunch_full_vmem_sha256"]
                or phase["expected_sha256"] != paired["postlaunch_sha256"]
                or phase["expected_sha256"] != sample["full_vmem_sha256"]
                or phase["model_profile_cycles"] != sample["kernel_cycle_delta32_dbg1"]
                or phase["model_instret"] != sample["instruction_csr"]
                or phase["model_cycles"] != sample["device_cycles"]
                or paired_row["prelaunch_full_vmem_sha256"] != phase["staged_vmem_sha256"]
                or paired_row["postlaunch_full_vmem_sha256"] != phase["expected_sha256"]
                or sparse["model_prelaunch_full_vmem_sha256"] != phase["staged_vmem_sha256"]
                or len(input_regions) != 2
                or [row.get("purpose") for row in input_regions] != ["activation", "weight"]
                or any(
                    sha(prelaunch[row["vmem_byte_address"] : row["vmem_byte_address"] + 4 * row["word_count"]])
                    != row["sha256"]
                    for row in input_regions
                )
                or sha(
                    expected[
                        output_region["vmem_byte_address"] : output_region["vmem_byte_address"]
                        + 4 * output_region["word_count"]
                    ]
                )
                != output_region["sha256"]
            ):
                raise ValueError(f"phase {index} differs from gate model, paired state, or compiler receipt")
        if mlp_model or layer_model:
            modeled = model["runs"][0][index]
            image = compiled_manifest["images"][phase["name"]]
            state = state_manifest["phase_states"][index]
            compile_raw = asset(
                package,
                phase["compiler_receipt_file"],
                phase["compiler_receipt_bytes"],
                phase["compiler_receipt_sha256"],
            )
            source_raw = asset(
                package,
                phase["source_receipt_file"],
                phase["source_receipt_bytes"],
                phase["source_receipt_sha256"],
            )
            compiled = json.loads(compile_raw)
            source = json.loads(source_raw)
            if (
                phase["name"] != abi["phase_names"][index]
                or phase["name"] != modeled["phase"]
                or phase["name"] != state["phase"]
                or phase["program_sha256"] != modeled["program_sha256"]
                or phase["program_sha256"] != model["program_sha256"][index]
                or phase["program_sha256"] != image["program_sha256"]
                or phase["program_bytes"] != image["program_bytes"]
                or phase["compiler_receipt_sha256"] != image["compile_receipt_sha256"]
                or phase["source_receipt_sha256"] != abi["source_receipt_sha256_by_phase"][phase["name"]]
                or phase["staged_vmem_sha256"] != modeled["prelaunch_full_vmem_sha256"]
                or phase["staged_vmem_sha256"] != state["prelaunch_sha256"]
                or phase["expected_sha256"] != modeled["full_vmem_sha256"]
                or phase["expected_sha256"] != state["postlaunch_sha256"]
                or phase["model_profile_cycles"] != modeled["target_cycles_dbg1"]
                or phase["model_cycles"] != modeled["program_cycles"]
                or phase["model_instret"] != modeled["instret"]
                or modeled["immutable_upload_bytes"]
                != sum(upload["bytes"] for upload in phase["uploads"] if upload["kind"] != "initial_state")
                or (
                    layer_model
                    and index > 0
                    and [(u["byte"], u["bytes"], u["sha256"], u["category"]) for u in modeled["uploads"]]
                    != [(u["byte"], u["bytes"], u["sha256"], u["category"]) for u in phase["uploads"]]
                )
                or compiled.get("program_sha256") != phase["program_sha256"]
                or compiled.get("program_bytes") != phase["program_bytes"]
                or compiled.get("source_receipt_sha256") != phase["source_receipt_sha256"]
                or compiled.get("virtual_sha256") != source.get("virtual_sha256")
                or compiled.get("virtual_sha256") != abi["sources_sha256"][phase["name"] + ".mlir"]
                or compiled.get("mode_flag") != "--atlas-bringup-no-dram"
                or compiled.get("compiler_pass")
                != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
                or compiled.get("requires_dram") is not False
                or compiled.get("dma_instruction_count") != 0
                or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
            ):
                raise ValueError(f"phase {index} differs from MLP source, compiler, or model receipt")
        if not (0 < phase["model_profile_cycles"] <= phase["model_cycles"] and phase["model_instret"] > 0):
            raise ValueError(f"phase {index} has invalid model counters")
        if index == 0 and len(phase["uploads"]) != 1:
            raise ValueError("first phase must initialize the entire admitted VMEM")
        if index > 0 and prior is None:
            raise ValueError("phase predecessor missing")
        staged = bytearray(prior) if prior is not None else bytearray(VMEM_BYTES)
        prior_end = -1
        for upload in phase["uploads"]:
            if (
                upload["kind"] != ("initial_state" if index == 0 else "immutable_phase_input")
                or upload.get("category", "initial_state" if index == 0 else "unclassified_input")
                not in (
                    {"initial_state"}
                    if index == 0
                    else {"weights_in", "activation_in", "unclassified_input", "board_staging"}
                )
                or type(upload["byte"]) is not int
                or type(upload["bytes"]) is not int
                or upload["bytes"] <= 0
                or upload["byte"] % 4
                or upload["bytes"] % 4
                or upload["byte"] <= prior_end
                or upload["byte"] + upload["bytes"] > VMEM_BYTES
            ):
                raise ValueError(f"phase {index} has unsafe or overlapping upload")
            data = asset(package, upload["file"], upload["bytes"], upload["sha256"])
            staged[upload["byte"] : upload["byte"] + len(data)] = data
            prior_end = upload["byte"] + len(data) - 1
        if sha(staged) != phase["staged_vmem_sha256"]:
            raise ValueError(f"phase {index} stage does not derive from preceding output")
        if index == 0 and (phase["uploads"][0]["byte"] != 0 or phase["uploads"][0]["bytes"] != VMEM_BYTES):
            raise ValueError("initial stage does not cover admitted VMEM")
        prior = expected
    return manifest, phases


def render(package: Path, manifest: dict, phases: list[dict]) -> str:
    manifest_bytes = (package / "manifest.json").read_bytes()
    imem_backup_bytes = max(phase["program_bytes"] for phase in phases)
    rows = [
        "# Generated guarded Atlas connected episode. No flash, reset, DMA, or DRAM.",
        "proc readhex {address} {",
        "  set line [mdw $address 1]",
        '  if {![regexp {:[[:space:]]*([0-9a-fA-F]+)} $line whole hex]} { error "cannot parse mdw $address: $line" }',
        "  return [string tolower $hex]",
        "}",
        'proc checkhex {label actual expected} { if {$actual ne $expected} { error "$label mismatch: $actual expected $expected" } }',
        "proc sha_file {path} {",
        "  set line [exec sha256sum -- $path]",
        '  if {![regexp {^([0-9a-f]{64})[[:space:]]} $line whole digest]} { error "cannot hash $path: $line" }',
        "  return $digest",
        "}",
        "proc check_asset {path bytes digest} {",
        '  if {![file isfile $path] || [file size $path] != $bytes || [sha_file $path] ne $digest} { error "asset mismatch: $path" }',
        "}",
        "set asset_dir [file dirname [file normalize [info script]]]",
        f"set episode_name {manifest['workload']}_prefix_{len(phases)}",
        'set run_dir ""',
        "set host_may_be_halted 0",
        "set atlas_may_be_running 0",
        "set vm_saved 0",
        "set im_saved 0",
        "set vm_touched 0",
        "set im_touched 0",
        "set result [catch {",
        f"  check_asset [file join $asset_dir manifest.json] {len(manifest_bytes)} {sha(manifest_bytes)}",
        f"  check_asset [file join $asset_dir model_receipt.json] {len((package / 'model_receipt.json').read_bytes())} {manifest['model_receipt_sha256']}",
    ]
    for name, key in (
        ("paired_manifest.json", "paired_manifest"),
        ("sparse_manifest.json", "sparse_manifest"),
        ("source_abi.json", "source_abi"),
        ("compiled_manifest.json", "compiled_manifest"),
        ("state_manifest.json", "state_manifest"),
    ):
        if f"{key}_sha256" in manifest and f"{key}_bytes" in manifest:
            rows.append(
                f"  check_asset [file join $asset_dir {name}] {manifest[f'{key}_bytes']} {manifest[f'{key}_sha256']}"
            )
    for phase in phases:
        rows.append(
            f"  check_asset [file join $asset_dir {phase['program_file']}] "
            f"{phase['program_bytes']} {phase['program_sha256']}"
        )
        if "compiler_receipt_file" in phase:
            rows.append(
                f"  check_asset [file join $asset_dir {phase['compiler_receipt_file']}] "
                f"{phase['compiler_receipt_bytes']} {phase['compiler_receipt_sha256']}"
            )
        if "source_receipt_file" in phase:
            rows.append(
                f"  check_asset [file join $asset_dir {phase['source_receipt_file']}] "
                f"{phase['source_receipt_bytes']} {phase['source_receipt_sha256']}"
            )
        rows.append(
            f"  check_asset [file join $asset_dir {phase['expected_file']}] {VMEM_BYTES} {phase['expected_sha256']}"
        )
        for upload in phase["uploads"]:
            rows.append(f"  check_asset [file join $asset_dir {upload['file']}] {upload['bytes']} {upload['sha256']}")
    rows += [
        f'  echo "ASSETS_VERIFIED PHASES={len(phases)} MANIFEST_SHA256={sha(manifest_bytes)}"',
        "  if {[info exists ::env(ATLAS_RUN_SCRATCH_DIR)]} {",
        "    set scratch_base $::env(ATLAS_RUN_SCRATCH_DIR)",
        '    if {[string index $scratch_base 0] ne "/"} { error "scratch path must be absolute" }',
        "  } else { set scratch_base [file join $asset_dir .tmp] }",
        "  file mkdir $scratch_base",
        '  set run_dir [file join $scratch_base "$episode_name-[clock seconds]-[pid]"]',
        '  if {[file exists $run_dir]} { error "refusing to reuse backup directory" }',
        "  file mkdir $run_dir",
        "  set vm_backup [file join $run_dir vmem-before.bin]",
        "  set im_backup [file join $run_dir imem-before.bin]",
        '  echo "BACKUP_DIR=$run_dir"',
        "  init",
        "  set host_may_be_halted 1",
        "  halt",
        "  set misa_line [reg misa]",
        '  if {![string match *0x800000000034112d* $misa_line]} { error "unexpected host MISA: $misa_line" }',
        '  echo "HOST_MISA=$misa_line"',
        "  mww 0x00040018 0",
        "  checkhex EXEC_STOP [readhex 0x00040018] 00000000",
        "  set prior_status [readhex 0x00040008]",
        '  if {$prior_status ne "00000001" && $prior_status ne "00000005"} { error "unexpected Atlas status $prior_status" }',
        "  set backup_start [clock milliseconds]",
        f"  dump_image $vm_backup {VMEM_BASE:#010x} {VMEM_BYTES}",
        f'  if {{![file isfile $vm_backup] || [file size $vm_backup] != {VMEM_BYTES}}} {{ error "VMEM backup missing or truncated" }}',
        f"  verify_image $vm_backup {VMEM_BASE:#010x} bin",
        "  set vm_saved 1",
        f"  dump_image $im_backup {IMEM_BASE:#010x} {imem_backup_bytes}",
        f'  if {{![file isfile $im_backup] || [file size $im_backup] != {imem_backup_bytes}}} {{ error "IMEM backup missing or truncated" }}',
        f"  verify_image $im_backup {IMEM_BASE:#010x} bin",
        "  set im_saved 1",
        f'  echo "BACKUP_VERIFIED VMEM_BYTES={VMEM_BYTES} IMEM_BYTES={imem_backup_bytes} WALL_MS=[expr {{[clock milliseconds]-$backup_start}}] VMEM_SHA256=[sha_file $vm_backup] IMEM_SHA256=[sha_file $im_backup]"',
    ]
    for phase in phases:
        index = phase["index"]
        activation_bytes = sum(u["bytes"] for u in phase["uploads"] if u["kind"] == "initial_state")
        immutable_bytes = sum(u["bytes"] for u in phase["uploads"] if u["kind"] != "initial_state")
        rows += [
            f'  echo "PHASE_BEGIN INDEX={index} NAME={phase["name"]}"',
            "  mww 0x00040018 0",
            "  checkhex EXEC_STOP [readhex 0x00040018] 00000000",
            "  mww 0x00040010 0",
            "  mww 0x00040014 0",
            "  mww 0x00040004 0",
            "  checkhex DBG0_CLEARED [readhex 0x00040010] 00000000",
            "  checkhex DBG1_CLEARED [readhex 0x00040014] 00000000",
            "  checkhex INSTRET_CLEARED [readhex 0x00040004] 00000000",
            "  set upload_start [clock milliseconds]",
        ]
        for upload in phase["uploads"]:
            address = VMEM_BASE + upload["byte"]
            rows += [
                "  set vm_touched 1",
                f"  load_image [file join $asset_dir {upload['file']}] {address:#010x} bin",
                f"  verify_image [file join $asset_dir {upload['file']}] {address:#010x} bin",
            ]
        rows += [
            f'  echo "PHASE_UPLOAD INDEX={index} ACTIVATION_BYTES={activation_bytes} IMMUTABLE_BYTES={immutable_bytes} WALL_MS=[expr {{[clock milliseconds]-$upload_start}}]"',
            "  set program_start [clock milliseconds]",
            "  set im_touched 1",
            f"  load_image [file join $asset_dir {phase['program_file']}] {IMEM_BASE:#010x} bin",
            f"  verify_image [file join $asset_dir {phase['program_file']}] {IMEM_BASE:#010x} bin",
            f'  echo "PHASE_IMEM INDEX={index} BYTES={phase["program_bytes"]} WALL_MS=[expr {{[clock milliseconds]-$program_start}}] SHA256={phase["program_sha256"]}"',
            "  set control_start [clock milliseconds]",
            "  set atlas_may_be_running 1",
            "  mww 0x00040018 1",
            "  set finished 0",
            "  for {set attempt 0} {$attempt < 200} {incr attempt} {",
            "    set status [readhex 0x00040008]",
            '    if {$status eq "00000005"} { set finished 1; break }',
            '    if {$status ne "00000000" && $status ne "00000001"} { error "unexpected Atlas status $status" }',
            "  }",
            f'  if {{!$finished}} {{ error "phase {index} did not ECALL within 200 status reads" }}',
            "  checkhex EXEC_AFTER_ECALL [readhex 0x00040018] 00000000",
            "  scan [readhex 0x00040004] %x retired",
            f'  if {{$retired != {phase["model_instret"]}}} {{ error "phase {index} instret $retired differs from model {phase["model_instret"]}" }}',
            "  checkhex DBG0_COMPLETION [readhex 0x00040010] 00000001",
            "  scan [readhex 0x00040014] %x cycles",
            f'  if {{$cycles < 1 || $cycles > 1000000}} {{ error "phase {index} invalid DBG1 cycle delta $cycles" }}',
            f'  echo "PHASE_CONTROL INDEX={index} WALL_MS=[expr {{[clock milliseconds]-$control_start}}] BOARD_CYCLES=$cycles MODEL_PROFILE_CYCLES={phase["model_profile_cycles"]} BOARD_INSTRET=$retired"',
            "  set output_start [clock milliseconds]",
            f"  verify_image [file join $asset_dir {phase['expected_file']}] {VMEM_BASE:#010x} bin",
            f'  echo "PHASE_OUTPUT INDEX={index} VERIFIED_BYTES={VMEM_BYTES} WALL_MS=[expr {{[clock milliseconds]-$output_start}}] EXPECTED_SHA256={phase["expected_sha256"]}"',
            "  mww 0x00040018 0",
            "  checkhex EXEC_FINAL [readhex 0x00040018] 00000000",
            "  set atlas_may_be_running 0",
            f'  echo "PHASE_RESULT=PASS INDEX={index} BOARD_CYCLES=$cycles INSTRET=$retired"',
        ]
    rows += [
        "} failure]",
        "set stop_rc 0",
        'set stop_failure ""',
        "if {$atlas_may_be_running} {",
        "  set stop_rc [catch { mww 0x00040018 0; checkhex EXEC_CLEANUP [readhex 0x00040018] 00000000 } stop_failure]",
        '  echo "ATLAS_STOP_CLEANUP_RC=$stop_rc $stop_failure"',
        "}",
        "set vm_restore_rc 0",
        'set vm_restore_failure ""',
        "if {$vm_touched} {",
        "  if {$vm_saved && !$stop_rc} {",
        "    set vm_restore_rc [catch {",
        "      set restore_start [clock milliseconds]",
        f"      load_image $vm_backup {VMEM_BASE:#010x} bin",
        f"      verify_image $vm_backup {VMEM_BASE:#010x} bin",
        f'      echo "VMEM_RESTORED_BYTES={VMEM_BYTES} WALL_MS=[expr {{[clock milliseconds]-$restore_start}}] SHA256=[sha_file $vm_backup]"',
        "    } vm_restore_failure]",
        '  } else { set vm_restore_rc 1; set vm_restore_failure "VMEM dirty without verified backup or Atlas stop" }',
        "}",
        "set im_restore_rc 0",
        'set im_restore_failure ""',
        "if {$im_touched} {",
        "  if {$im_saved && !$stop_rc} {",
        "    set im_restore_rc [catch {",
        "      set restore_start [clock milliseconds]",
        f"      load_image $im_backup {IMEM_BASE:#010x} bin",
        f"      verify_image $im_backup {IMEM_BASE:#010x} bin",
        f'      echo "IMEM_RESTORED_BYTES={imem_backup_bytes} WALL_MS=[expr {{[clock milliseconds]-$restore_start}}] SHA256=[sha_file $im_backup]"',
        "    } im_restore_failure]",
        '  } else { set im_restore_rc 1; set im_restore_failure "IMEM dirty without verified backup or Atlas stop" }',
        "}",
        "set resume_rc 0",
        'set resume_failure ""',
        "if {$host_may_be_halted && !$stop_rc && !$vm_restore_rc && !$im_restore_rc} {",
        "  set resume_rc [catch { resume } resume_failure]",
        '  echo "HOST_RESUME_RC=$resume_rc $resume_failure"',
        "} elseif {$host_may_be_halted} {",
        '  echo "HOST_HELD_HALTED_FOR_RECOVERY=1 BACKUP_DIR=$run_dir"',
        "}",
        "if {$result || $stop_rc || $vm_restore_rc || $im_restore_rc || $resume_rc} {",
        '  echo "RUN_RESULT=FAIL CASE=$episode_name $failure $stop_failure $vm_restore_failure $im_restore_failure"',
        "} else {",
        f'  echo "RUN_RESULT=PASS CASE=$episode_name PHASES={len(phases)} BACKUP_DIR=$run_dir"',
        "}",
        "shutdown",
    ]
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--phases", type=int, help="connected prefix length; default is all phases")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    manifest = json.loads((package / "manifest.json").read_text())
    count = args.phases if args.phases is not None else manifest["phase_count"]
    manifest, phases = validate(package, count)
    if args.out.exists():
        raise ValueError("output Tcl must be fresh")
    args.out.write_text(render(package, manifest, phases))
    print(
        json.dumps(
            {
                "phases": count,
                "runner_sha256": sha(args.out.read_bytes()),
                "program_upload_bytes": sum(p["program_bytes"] for p in phases),
                "activation_upload_bytes": sum(
                    u["bytes"] for p in phases for u in p["uploads"] if u["kind"] == "initial_state"
                ),
                "immutable_upload_bytes": sum(
                    u["bytes"] for p in phases for u in p["uploads"] if u["kind"] == "immutable_phase_input"
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
