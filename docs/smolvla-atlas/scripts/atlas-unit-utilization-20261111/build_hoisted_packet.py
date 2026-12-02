"""Build a SEPARATE FireSim packet for the scalar-exponent-hoisted vision q_proj
program. Never mutates the finalized paired packet; copies hash-verified data."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path

root = Path(__file__).resolve().parent.parent
paired = root / ".tmp/vision-qproj-profiled-packet"
out = root / ".tmp/vision-qproj-hoisted-profiled-packet"
assert not out.exists(), "refusing to overwrite an existing packet"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
base = json.loads((paired / "manifest.json").read_text())
assert base["qualification_status"] == "TWO_SEED_EXACT_NPU_MODEL"
oracle = json.loads(
    (
        root / "model2mlir/workloads/smolvla/fixtures/full_session_seed0/vision_qproj_mxu1_oracle_receipt.json"
    ).read_text()
)
dense = oracle["oracle_dense_bf16_sha256"]
assert dense == base["expected_output"]["dense_sha256"]
binary = root / ".tmp/vision-full-native-hoisted-profiled.bin"
virtual = root / ".tmp/vision-full-native-hoisted-virtual.mlir"
machine = root / ".tmp/vision-full-native-hoisted-profiled.mlir"
assert sha(binary) == "a8c8903821c5225e96cd14592949f21588748de9529614c3d227482ba170bb68"
out.mkdir()
for item in base["dram_windows"]:
    shutil.copyfile(paired / item["name"], out / item["name"])
    assert sha(out / item["name"]) == item["sha256"]
eo = base["expected_output"]
for key in ("name", "dense_name"):
    shutil.copyfile(paired / eo[key], out / eo[key])
assert sha(out / eo["name"]) == eo["sha256"] and sha(out / eo["dense_name"]) == dense
shutil.copyfile(binary, out / "program.bin")
# Locate profile markers in this binary: same CSR encodings as the paired packet.
words = struct.unpack("<%dI" % (binary.stat().st_size // 4), binary.read_bytes())
pw = struct.unpack("<%dI" % ((paired / "program.bin").stat().st_size // 4), (paired / "program.bin").read_bytes())
want = [pw[m["word_index"]] for m in base["profile_markers"]]
csr = [i for i, w in enumerate(words) if (w & 0x7F) == 0x73 and (w >> 20) in (3072, 3089)]
assert [words[i] for i in csr] == want, (csr, [hex(words[i]) for i in csr])
markers = [dict(m, word_index=i) for m, i in zip(base["profile_markers"], csr)]
receipts = {}
for seed in (317, 719):
    src = root / f".tmp/vision-full-native-hoisted-profiled-model{seed}.json"
    row = json.loads(src.read_text())
    assert row["seed"] == seed and row["vmem_bytes"] == 1048576 and row["modeled_dram"]
    assert row["pipeline"] == "atlas-compile" and row["program_sha256"] == sha(binary)
    assert row["output_dense_sha256"] == dense and row["output_tiled_sha256"] == eo["sha256"]
    assert row["halted"] and row["runtime_errors"] == "0" and row["status_u32"] == 0
    assert row["input_preserved"] and not row["sampled_independent_oracle"]["mismatches"]
    assert row["source_quantization_id"] == base["source_quantization_id"]
    assert row["source_fixture_sha256"] == base["source_capture_fixture_sha256"]
    dest = f"hoisted-model-seed{seed}.json"
    shutil.copyfile(src, out / dest)
    receipts[str(seed)] = dict(
        name=dest,
        sha256=sha(out / dest),
        cycles=row["cycles"],
        retired_instructions=row["total_instructions"],
        dma_instructions=row["model_exu_stats"]["DMA0"]["instructions"],
        dma_busy_cycles=row["model_exu_stats"]["DMA0"]["busy_cycles"],
        mxu1_busy_cycles=row["model_exu_stats"]["Matrix1"]["busy_cycles"],
    )
r = receipts["317"]
assert {k: v for k, v in r.items() if k not in ("name", "sha256")} == {
    k: v for k, v in receipts["719"].items() if k not in ("name", "sha256")
}
mc, nc, kc = 32, 24, 24
a, w, stores, exps = mc * kc, mc * nc * kc, mc * nc, 2
transfers = a + w + stores + exps
dma_bytes = (a + w) * 1024 + (stores + exps) * 2048
assert r["dma_instructions"] == transfers + 2, (r["dma_instructions"], transfers)
resident = base["variants"]["resident-a"]["model_two_seed_receipts"]["317"]["cycles"]
ordered = base["variants"]["ordered"]["model_two_seed_receipts"]["317"]["cycles"]
m = {
    k: v
    for k, v in base.items()
    if k not in ("variants", "speedup_model_ordered_over_resident_a", "profile_markers_both_variants")
}
m.update(
    schema="atlas.vision_qproj_profiled_firesim_handoff.v1",
    qualification_status="TWO_SEED_EXACT_NPU_MODEL",
    compiler_pipeline="registered --atlas-compile=profile-kernel-cycles=true program-size-limit-bytes=65536 (Atlas-MLIR 89cd2e2 scalar exponent-page hoist on top of 583a0d1 A-resident), --verify-atlas-timing passed",
    compiler_virtual_ir_sha256=sha(virtual),
    compiler_machine_ir_sha256=sha(machine),
    compiler_program_sha256=sha(binary),
    compiler_program_bytes=binary.stat().st_size,
    program="program.bin",
    profile_markers=markers,
    variants={
        "resident-a-exp-hoist": dict(
            program="program.bin",
            program_sha256=sha(binary),
            program_bytes=binary.stat().st_size,
            compiler_virtual_ir_sha256=sha(virtual),
            compiler_machine_ir_sha256=sha(machine),
            model_two_seed_receipts=receipts,
            generated_atlas_dma=dict(
                activation_1k_loads=a,
                weight_1k_loads=w,
                output_2k_stores=stores,
                exponent_2k_loads=exps,
                transfer_commands=transfers,
                transfer_bytes=dma_bytes,
            ),
            source_useful_mac_fraction_nominal=603979776 / (1024 * r["cycles"]),
        )
    },
    baseline_packet=dict(
        path=".tmp/vision-qproj-profiled-packet/manifest.json",
        manifest_sha256=sha(paired / "manifest.json"),
        resident_a_cycles=resident,
        ordered_cycles=ordered,
    ),
    speedup_model_resident_a_over_hoisted=resident / r["cycles"],
    speedup_model_ordered_over_hoisted=ordered / r["cycles"],
    model_proof_scope="two distinct randomized seeds 317/719, 1MiB VMEM, same pinned source FP8 and full independent 786432-word BF16 oracle; modeled DRAM uncalibrated to U250",
)
(out / "manifest.json").write_text(json.dumps(m, sort_keys=True, indent=2) + "\n")
print(
    json.dumps(
        dict(
            manifest_sha256=sha(out / "manifest.json"),
            markers=[x["word_index"] for x in markers],
            variant=m["variants"],
            resident_over_hoisted=m["speedup_model_resident_a_over_hoisted"],
            ordered_over_hoisted=m["speedup_model_ordered_over_hoisted"],
        ),
        indent=2,
    )
)
