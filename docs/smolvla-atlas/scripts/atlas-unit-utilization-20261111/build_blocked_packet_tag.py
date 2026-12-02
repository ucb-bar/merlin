"""Build a SEPARATE FireSim packet for the blocked-a-vmem vision q_proj program (Atlas-MLIR c68ac2e).
Never mutates existing packets; copies hash-verified data from the finalized paired packet."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
paired = root / ".tmp/vision-qproj-profiled-packet"
hoisted = root / ".tmp/vision-qproj-hoisted-profiled-packet"
ROWS = int(sys.argv[1])
STEM = sys.argv[2]
TAG = sys.argv[3]
RECEIPT = sys.argv[4]
out = root / f".tmp/vision-qproj-{TAG}-profiled-packet"
assert not out.exists(), "refusing to overwrite an existing packet"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
base = json.loads((paired / "manifest.json").read_text())
hman = json.loads((hoisted / "manifest.json").read_text())
assert base["qualification_status"] == hman["qualification_status"] == "TWO_SEED_EXACT_NPU_MODEL"
dense = base["expected_output"]["dense_sha256"]
binary = root / f".tmp/blk/{STEM}-m.bin"
virtual = root / f".tmp/blk/{STEM}.mlir"
machine = root / f".tmp/blk/{STEM}-m.mlir"
layout = json.loads((root / f".tmp/blk/{STEM}.layout.json").read_text())
assert layout["operand_reuse"] == "blocked-a-vmem" and layout["operand_reuse_rows"] == ROWS
assert [w["address"] for w in base["dram_windows"]] == layout["input_addresses"] + layout["exponent_addresses"]
assert (
    base["expected_output"]["address"] == layout["output_addresses"][0]
    and base["status_word"]["address"] == layout["status_address"]
)
src = json.loads((root / ".tmp/vision-full-native-hoisted-profiled-model317.json").read_text())
out.mkdir()
for item in base["dram_windows"]:
    shutil.copyfile(paired / item["name"], out / item["name"])
    assert sha(out / item["name"]) == item["sha256"]
eo = base["expected_output"]
for key in ("name", "dense_name"):
    shutil.copyfile(paired / eo[key], out / eo[key])
assert sha(out / eo["name"]) == eo["sha256"] and sha(out / eo["dense_name"]) == dense
shutil.copyfile(binary, out / "program.bin")
words = struct.unpack("<%dI" % (binary.stat().st_size // 4), binary.read_bytes())
pw = struct.unpack("<%dI" % ((paired / "program.bin").stat().st_size // 4), (paired / "program.bin").read_bytes())
want = [pw[m["word_index"]] for m in base["profile_markers"]]
csr = [i for i, w in enumerate(words) if (w & 0x7F) == 0x73 and (w >> 20) in (3072, 3089)]
assert [words[i] for i in csr] == want, (csr,)
markers = [dict(m, word_index=i) for m, i in zip(base["profile_markers"], csr)]
receipts = {}
for seed in (317, 719):
    s = root / f".tmp/blk/{RECEIPT}{seed}.json"
    row = json.loads(s.read_text())
    assert row["seed"] == seed and row["vmem_bytes"] == 1048576 and row["modeled_dram"] and row["numerics"] == "rtl"
    assert row["program_sha256"] == sha(binary) and row["shape_mnk"] == [1024, 768, 768]
    assert (
        row["output_dense_sha256"] == dense == row["expected_dense_sha256"]
        and row["output_tiled_sha256"] == eo["sha256"]
    )
    assert (
        row["halted"]
        and row["runtime_errors"] == "0"
        and row["status_u32"] == 0
        and row["input_preserved"]
        and row["exact"]
    )
    assert row["a_sha256"] == src["source_activation_fp8_sha256"] and row["w_sha256"] == src["source_weight_fp8_sha256"]
    assert row["exponents"] == [-5, -10]
    dest = f"{TAG}-model-seed{seed}.json"
    shutil.copyfile(s, out / dest)
    receipts[str(seed)] = dict(
        name=dest,
        sha256=sha(out / dest),
        cycles=row["cycles"],
        retired_instructions=row["total_instructions"],
        dma_instructions=row["model_exu_stats"]["DMA0"]["instructions"],
        dma_busy_cycles=row["model_exu_stats"]["DMA0"]["busy_cycles"],
        mxu1_busy_cycles=row["model_exu_stats"]["Matrix1"]["busy_cycles"],
        lsu_busy_cycles=row["model_exu_stats"]["LSU"]["busy_cycles"],
        vpu_busy_cycles=row["model_exu_stats"]["Vector0"]["busy_cycles"],
    )
strip = lambda r: {k: v for k, v in r.items() if k not in ("name", "sha256")}
assert strip(receipts["317"]) == strip(receipts["719"])
r = receipts["317"]
sys.path.insert(0, str(root / "atlas-mlir/python"))
from atlas_mlir_native.blocked_reuse import generated_dma

dma = generated_dma((32, 24, 24), ROWS)
assert r["dma_instructions"] == dma["transfer_commands"] + 2
m = {
    k: v
    for k, v in base.items()
    if k not in ("variants", "speedup_model_ordered_over_resident_a", "profile_markers_both_variants")
}
resident = base["variants"]["resident-a"]["model_two_seed_receipts"]["317"]["cycles"]
ordered = base["variants"]["ordered"]["model_two_seed_receipts"]["317"]["cycles"]
hcycles = hman["variants"]["resident-a-exp-hoist"]["model_two_seed_receipts"]["317"]["cycles"]
m.update(
    qualification_status="TWO_SEED_EXACT_NPU_MODEL",
    compiler_pipeline="registered --atlas-compile=profile-kernel-cycles=true program-size-limit-bytes=65536 with Atlas-MLIR "
    + (
        "c0aac48 dma-serialize=true over de9a495 (factor hoist + inline stores) "
        if "serial" in TAG
        else "de9a495 (factor hoist + inline stores) "
        if "inline" in TAG
        else "96fc33c (factor hoist) "
        if "hoist" in TAG
        else "c68ac2e (policy tip 99b44cb, identical IR) "
    )
    + f"operand_reuse=blocked-a-vmem rows={ROWS}"
    + (
        " (atlas.dram_extended_spill_frame, ATLAS_QLOOP_BLOCK_PRODUCTS=384)"
        if ROWS == 16
        else " (native-route default)"
    )
    + "; --verify-atlas-timing passed",
    compiler_virtual_ir_sha256=sha(virtual),
    compiler_machine_ir_sha256=sha(machine),
    compiler_program_sha256=sha(binary),
    compiler_program_bytes=binary.stat().st_size,
    program="program.bin",
    profile_markers=markers,
    vmem_physical_end_bytes_exclusive=(131072 + 4096) * 4
    + int(__import__("re").search(r"frame_words_used = (\d+)", machine.read_text()).group(1)) * 4,
    variants={
        f"blocked-a-vmem-{ROWS}"
        + (
            "-inline-stores-dma-serialized"
            if "serial" in TAG
            else "-inline-stores"
            if "inline" in TAG
            else "-factor-hoist"
            if "hoist" in TAG
            else ""
        ): dict(
            program="program.bin",
            program_sha256=sha(binary),
            program_bytes=binary.stat().st_size,
            compiler_virtual_ir_sha256=sha(virtual),
            compiler_machine_ir_sha256=sha(machine),
            model_two_seed_receipts=receipts,
            generated_atlas_dma=dma,
            source_useful_mac_fraction_nominal=603979776 / (1024 * r["cycles"]),
        )
    },
    baseline_packets=dict(
        paired=dict(
            path=".tmp/vision-qproj-profiled-packet/manifest.json",
            manifest_sha256=sha(paired / "manifest.json"),
            ordered_cycles=ordered,
            resident_a_cycles=resident,
        ),
        hoisted=dict(
            path=".tmp/vision-qproj-hoisted-profiled-packet/manifest.json",
            manifest_sha256=sha(hoisted / "manifest.json"),
            hoisted_cycles=hcycles,
        ),
    ),
    speedup_model_hoisted_over_blocked=hcycles / r["cycles"],
    speedup_model_resident_a_over_blocked=resident / r["cycles"],
    speedup_model_ordered_over_blocked=ordered / r["cycles"],
    model_proof_scope="two distinct randomized seeds 317/719, 1MiB VMEM, same pinned source FP8, full 786432-word BF16 output equals independent dense oracle; modeled DRAM uncalibrated to U250",
)
(out / "manifest.json").write_text(json.dumps(m, sort_keys=True, indent=2) + "\n")
print(
    json.dumps(
        dict(
            manifest_sha256=sha(out / "manifest.json"),
            markers=csr,
            cycles=r["cycles"],
            dma=dma,
            hoisted_over=m["speedup_model_hoisted_over_blocked"],
            resident_over=m["speedup_model_resident_a_over_blocked"],
            ordered_over=m["speedup_model_ordered_over_blocked"],
        ),
        indent=1,
    )
)
