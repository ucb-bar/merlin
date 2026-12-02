"""Seal the paired compiler-generated source-value vision FireSim handoff."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent.parent
packet = root / ".tmp/vision-qproj-profiled-packet"
manifest_path = packet / "manifest.json"
manifest = json.loads(manifest_path.read_text())
oracle = json.loads(
    (
        root / "model2mlir/workloads/smolvla/fixtures/full_session_seed0/vision_qproj_mxu1_oracle_receipt.json"
    ).read_text()
)
expected_dense = oracle["oracle_dense_bf16_sha256"]
assert expected_dense == manifest["expected_output"]["dense_sha256"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(packet / "program.bin") == manifest["compiler_program_sha256"]
for item in manifest["dram_windows"]:
    assert sha(packet / item["name"]) == item["sha256"]
assert sha(packet / manifest["expected_output"]["name"]) == manifest["expected_output"]["sha256"]
assert sha(packet / manifest["expected_output"]["dense_name"]) == expected_dense

variants = {}
for name, stem, program, virtual in (
    (
        "resident-a",
        "vision-full-native-profiled",
        "program.bin",
        ".tmp/vision-full-native-optimized/segments/region_001/atlas-virtual.mlir",
    ),
    (
        "ordered",
        "vision-full-native-ordered-profiled",
        "ordered-program.bin",
        ".tmp/vision-full-native-application/segments/region_001/atlas-virtual.mlir",
    ),
):
    binary = root / f".tmp/{stem}.bin"
    shutil.copyfile(binary, packet / program)
    receipts = {}
    for seed in (317, 719):
        source = root / f".tmp/{stem}-model{seed}.json"
        row = json.loads(source.read_text())
        assert row["seed"] == seed and row["vmem_bytes"] == 1048576
        assert row["modeled_dram"] and row["pipeline"] == "atlas-compile"
        assert row["program_sha256"] == sha(binary)
        assert row["output_dense_sha256"] == expected_dense
        assert row["output_tiled_sha256"] == manifest["expected_output"]["sha256"]
        assert row["halted"] and row["runtime_errors"] == "0" and row["status_u32"] == 0
        assert row["input_preserved"] and not row["sampled_independent_oracle"]["mismatches"]
        dest = f"{name}-model-seed{seed}.json"
        shutil.copyfile(source, packet / dest)
        receipts[str(seed)] = dict(
            name=dest,
            sha256=sha(packet / dest),
            cycles=row["cycles"],
            retired_instructions=row["total_instructions"],
            dma_instructions=row["model_exu_stats"]["DMA0"]["instructions"],
            dma_busy_cycles=row["model_exu_stats"]["DMA0"]["busy_cycles"],
            mxu1_busy_cycles=row["model_exu_stats"]["Matrix1"]["busy_cycles"],
        )
    assert receipts["317"]["cycles"] == receipts["719"]["cycles"]
    assert receipts["317"]["retired_instructions"] == receipts["719"]["retired_instructions"]
    mc, nc, kc = 32, 24, 24
    a = mc * nc * kc if name == "ordered" else mc * kc
    w, stores, exps = mc * nc * kc, mc * nc, 2 * mc * nc
    transfers = a + w + stores + exps
    dma_bytes = (a + w) * 1024 + (stores + exps) * 2048
    assert receipts["317"]["dma_instructions"] in (transfers, transfers + 1, transfers + 2)
    variants[name] = dict(
        program=program,
        program_sha256=sha(binary),
        program_bytes=binary.stat().st_size,
        compiler_virtual_ir_sha256=sha(root / virtual),
        compiler_machine_ir_sha256=sha(root / f".tmp/{stem}.mlir"),
        model_two_seed_receipts=receipts,
        generated_atlas_dma=dict(
            activation_1k_loads=a,
            weight_1k_loads=w,
            output_2k_stores=stores,
            exponent_2k_loads=exps,
            transfer_commands=transfers,
            transfer_bytes=dma_bytes,
        ),
        source_useful_mac_fraction_nominal=603979776 / (1024 * receipts["317"]["cycles"]),
    )
assert variants["ordered"]["program_sha256"] != variants["resident-a"]["program_sha256"]
assert (
    variants["resident-a"]["model_two_seed_receipts"]["317"]["cycles"]
    < variants["ordered"]["model_two_seed_receipts"]["317"]["cycles"]
)
manifest["qualification_status"] = "TWO_SEED_EXACT_NPU_MODEL"
manifest["model_proof_scope"] = (
    "two distinct randomized seeds, 1MiB VMEM, same pinned source FP8 and full independent 786432-word BF16 oracle; modeled DRAM uncalibrated to U250"
)
manifest["model_proof_receipt"] = (
    "model2mlir/workloads/smolvla/fixtures/full_session_seed0/vision_qproj_mxu1_oracle_receipt.json"
)
manifest["variants"] = variants
manifest["speedup_model_ordered_over_resident_a"] = (
    variants["ordered"]["model_two_seed_receipts"]["317"]["cycles"]
    / variants["resident-a"]["model_two_seed_receipts"]["317"]["cycles"]
)
manifest["dram_address_bounds_exclusive"] = [
    min(row["address"] for row in manifest["dram_windows"]),
    max(
        manifest["status_word"]["address"] + 2048,
        manifest["expected_output"]["address"] + manifest["expected_output"]["bytes"],
    ),
]
manifest["dram_transfer_scope"] = (
    "Atlas-generated DMA bytes/commands inside one kernel launch, excluding host ELF PT_LOAD source staging"
)
manifest["profile_markers_both_variants"] = manifest["profile_markers"]
manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
print(
    json.dumps(
        dict(
            manifest_sha256=sha(manifest_path),
            variants=variants,
            speedup=manifest["speedup_model_ordered_over_resident_a"],
        ),
        indent=2,
    )
)
