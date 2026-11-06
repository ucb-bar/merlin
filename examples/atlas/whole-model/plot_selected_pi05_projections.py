#!/usr/bin/env python3
"""Summarize selected-scale π₀.₅ projections from measured npu_model receipts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = ("q", "k", "v", "o", "gate", "up", "down")
UNITS = (
    ("MXU0", "MatrixExecutionUnitSystolic"),
    ("MXU1", "MatrixExecutionUnitInner"),
    ("VPU", "VectorExecutionUnit"),
    ("DMA", "DmaExecutionUnit"),
)


def rows(evidence: Path) -> list[dict]:
    result = []
    for name in NAMES:
        profile_path = evidence / f"pi05-selected-{name}-profile.json"
        profile = json.loads(profile_path.read_text())
        operand_path = evidence / f"pi05-selected-{name}-operands.json"
        operand = json.loads(operand_path.read_text())
        verification = json.loads((evidence / f"pi05-selected-{name}-verification.json").read_text())
        memory = profile["memory_contract"]
        if (
            profile["source_shape"] != operand["matrix_shape"]
            or profile["operand_scales"]
            != [
                2.0 ** (operand["activation_e8m0_code"] - 127),
                2.0 ** (operand["weight_e8m0_code"] - 127),
            ]
            or len(profile["samples"]) != 2
            or not profile["repeatability"]["passed"]
            or profile["real_operand_manifest_sha256"] != hashlib.sha256(operand_path.read_bytes()).hexdigest()
            or profile["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
            or memory["backend"] != "CurveMemoryBackend"
            or memory["numerics"] != "rtl"
            or memory["curve_sha256"] != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
            or verification["receipt_sha256"] != hashlib.sha256(profile_path.read_bytes()).hexdigest()
            or verification["operand_manifest_sha256"] != hashlib.sha256(operand_path.read_bytes()).hexdigest()
            or verification["program_sha256"] != profile["program_sha256"]
            or verification["device_cycles"] != [sample["device_cycles"] for sample in profile["samples"]]
            or verification["rtl_fma_sampled_mac_checks"] != 5
        ):
            raise ValueError(f"{name}: measured profile and selected operands differ")
        samples = profile["samples"]
        if samples[0]["output_sha256"] != samples[1]["output_sha256"]:
            raise ValueError(f"{name}: measured outputs differ between repetitions")
        sample = samples[-1]
        if any(launch["bottleneck"] != "DRAM" for launch in sample["launches"]):
            raise ValueError(f"{name}: not every launch has DRAM as its resource bound")
        if sample["resource_charges"]["DRAM"] != sample["resource_bound_cycles"]:
            raise ValueError(f"{name}: resource bound differs from DRAM charge")
        source_rms = operand["source_output_rms"]
        result.append(
            {
                "projection": name,
                "M": profile["source_shape"][0],
                "N": profile["source_shape"][1],
                "K": profile["source_shape"][2],
                "activation_e8m0_code": operand["activation_e8m0_code"],
                "weight_e8m0_code": operand["weight_e8m0_code"],
                "launches": len(sample["launches"]),
                "first_retained_cycles": samples[0]["device_cycles"],
                "warm_cycles": sample["device_cycles"],
                "load_bytes": sample["dma_load_bytes"],
                "store_bytes": sample["dma_store_bytes"],
                "mxu0_useful_peak_percent": 100 * sample["mxu0_peak_fraction"],
                "dram_bound_percent": 100 * sample["resource_bound_utilization"],
                "format_error_percent": 100 * operand["format_error_rms"] / source_rms,
                "device_error_percent": 100 * sample["numerical_comparison"]["error_vs_source_f32"]["rms"] / source_rms,
                "model_revision": profile["model_revision"],
                "memory_curve_sha256": memory["curve_sha256"],
                "program_sha256": profile["program_sha256"],
                "scale_selection_sha256": operand["scale_selection_sha256"],
                "rtl_fma_checked_cells": verification["rtl_fma_sampled_mac_checks"],
                **{f"{unit.lower()}_busy_percent": 100 * sample["unit_busy_fraction"][key] for unit, key in UNITS},
            }
        )
    if len({row["scale_selection_sha256"] for row in result}) != 1:
        raise ValueError("selected projections do not share one scale contract")
    scale_file = evidence.parent / "pi05_expert_e8m0_scales.json"
    if hashlib.sha256(scale_file.read_bytes()).hexdigest() != result[0]["scale_selection_sha256"]:
        raise ValueError("selected projection scale contract file differs")
    return result


def plot(data: list[dict], out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, (ax_cycles, ax_busy, ax_peak, ax_dram) = plt.subplots(
        1, 4, figsize=(15.2, 4.25), gridspec_kw={"width_ratios": [2.2, 3.4, 1.35, 1.55]}
    )
    yy = np.arange(len(data))
    cycles = np.array([row["warm_cycles"] / 1e6 for row in data])
    ax_cycles.barh(yy, cycles, color="#26749A", height=0.66)
    ax_cycles.set_yticks(yy, [row["projection"].upper() for row in data])
    ax_cycles.invert_yaxis()
    ax_cycles.set_xlim(0, 17)
    ax_cycles.set_xlabel("Device model cycles (millions)")
    ax_cycles.set_title("Full projection")
    ax_cycles.spines[["top", "right"]].set_visible(False)
    for index, value in enumerate(cycles):
        ax_cycles.text(value + 0.16, index, f"{value:.2f}", va="center", fontsize=8)

    busy = np.array([[row[f"{unit.lower()}_busy_percent"] for unit, _ in UNITS] for row in data])
    heat = ax_busy.imshow(busy, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    ax_busy.set_xticks(range(len(UNITS)), [unit for unit, _ in UNITS])
    ax_busy.set_yticks(yy, [row["projection"].upper() for row in data])
    ax_busy.set_title("Execution-unit busy cycles / model cycles")
    for (y, x), value in np.ndenumerate(busy):
        ax_busy.text(
            x, y, f"{value:.1f}%", ha="center", va="center", color="white" if value > 55 else "#172329", fontsize=8
        )
    fig.colorbar(heat, ax=ax_busy, fraction=0.035, pad=0.02, label="Busy (%)")

    useful = np.array([row["mxu0_useful_peak_percent"] for row in data])
    ax_peak.barh(yy, useful, color="#C78332", height=0.66)
    ax_peak.set_yticks(yy, [row["projection"].upper() for row in data])
    ax_peak.invert_yaxis()
    ax_peak.set_xlim(0, 1.8)
    ax_peak.set_xlabel("Useful MXU0 peak (%)")
    ax_peak.set_title("Useful throughput")
    ax_peak.spines[["top", "right"]].set_visible(False)
    for index, value in enumerate(useful):
        ax_peak.text(value + 0.025, index, f"{value:.2f}%", va="center", fontsize=8)

    dram = np.array([row["dram_bound_percent"] for row in data])
    ax_dram.barh(yy, dram, color="#548D74", height=0.66)
    ax_dram.set_yticks(yy, [row["projection"].upper() for row in data])
    ax_dram.invert_yaxis()
    ax_dram.set_xlim(0, 105)
    ax_dram.set_xlabel("DRAM lower bound / cycles (%)")
    ax_dram.set_title("Resource bound")
    ax_dram.spines[["top", "right"]].set_visible(False)
    for index, value in enumerate(dram):
        ax_dram.text(value + 1.2, index, f"{value:.1f}%", va="center", fontsize=8)

    fig.subplots_adjust(left=0.045, right=0.98, bottom=0.17, top=0.89, wspace=0.42)
    for extension in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
        fig.savefig(out / f"pi05_selected_projections.{extension}", dpi=300, metadata=metadata)
    plt.close(fig)


def report(data: list[dict], evidence: Path, out: Path) -> None:
    memory = json.loads((evidence / "pi05-selected-q-profile.json").read_text())["memory_contract"]
    lines = [
        "# π₀.₅ selected-scale expert projections",
        "",
        "These are seven **independent** projections from one expert decoder layer. Each uses a",
        "public checkpoint weight and a source PyTorch activation from a seeded input.",
        "Packed E4M3 values use the application's selected E8M0 codes. The programs ran at",
        'their complete source shapes on pinned `npu_model` with `numerics="rtl"` and',
        "the VCS-calibrated `CurveMemoryBackend`. No full layer, host dispatch, RTL, or board",
        "latency is measured here. Model output is not fed to the next projection.",
        "Q also has an actual TorchAO capture whose packed bytes match the generated C",
        "operand; the other six operands were packed directly with pinned RTL numerics.",
        "K and V had one warmup before the two retained samples. The other five retained",
        "a cold sample followed by a warm sample; their 27-cycle startup difference is",
        "removed from the warm-cycle column.",
        "The profiler checked output and surrounding memory guards. An independent",
        "verifier checked receipt, operand and program hashes, full output metrics,",
        "and five sampled cells against the pinned RTL FMA arithmetic mirror.",
        "The device programs have not run in RTL simulation.",
        "",
        f"- npu_model revision: `{data[0]['model_revision']}`",
        f"- DRAM timing curve SHA-256: `{memory['curve_sha256']}`",
        f"- [E8M0 selection](../pi05_expert_e8m0_scales.json) SHA-256: `{data[0]['scale_selection_sha256']}`",
        "- Reproduce this table and figure from `examples/atlas/whole-model`:",
        "  `python plot_selected_pi05_projections.py --evidence evidence --out evidence`.",
        "  Input profile and operand manifests sit beside this report.",
        "",
        "| Projection | M×N×K | A/W E8M0 | Launches | Warm cycles | Load/store MiB | "
        "MXU0 busy | MXU1 busy | VPU busy | DMA busy | Useful MXU0 peak | DRAM bound/cycles | "
        "Format error | Device error |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in data:
        lines.append(
            "| {projection} | {M}×{N}×{K} | {activation_e8m0_code}/{weight_e8m0_code} | "
            "{launches} | {warm_cycles:,} | {load:.2f}/{store:.2f} | {mxu0_busy_percent:.2f}% | "
            "{mxu1_busy_percent:.2f}% | {vpu_busy_percent:.2f}% | {dma_busy_percent:.2f}% | "
            "{mxu0_useful_peak_percent:.3f}% | {dram_bound_percent:.2f}% | "
            "{format_error_percent:.2f}% | {device_error_percent:.2f}% |".format(
                **row, load=row["load_bytes"] / 2**20, store=row["store_bytes"] / 2**20
            )
        )
    lines += [
        "",
        "[Projection plot (PNG)](pi05_selected_projections.png) ·",
        "[vector PDF](pi05_selected_projections.pdf) ·",
        "[exact metrics CSV](pi05_selected_projections.csv)",
        "",
        "`Busy` is the pinned model's execution-unit busy-cycle counter divided by total",
        "measured device cycles. Units can work concurrently, so these percentages must not",
        "be added. `Useful MXU0 peak` = `2MNK / (cycles × 2048 FLOP/cycle)`; it measures",
        "end-to-end useful projection throughput relative to the configured MXU0 peak.",
        "`DRAM bound/cycles` sums the peak-bandwidth lower bound for each launch:",
        "`ceil((load beats + store beats - 1) / peak bandwidth)`, then divides by",
        "measured cycles. It is not observed DRAM port occupancy. Load/store bytes",
        "count physical DMA traffic, including tile",
        "reloads. Errors are RMS relative to the source output RMS, not model quality.",
        "The figure shows cycles, four separate execution-unit busy counters, and useful",
        "MXU0 throughput. The CSV retains exact values and program hashes.",
        "",
        "The next measurement gate is a composed attention/MLP layer with each device",
        "output fed to the next operator, followed by host and RTL timing checks.",
        "",
    ]
    (out / "pi05_selected_projections.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = rows(args.evidence)
    with (args.out / "pi05_selected_projections.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    plot(data, args.out)
    report(data, args.evidence, args.out)


if __name__ == "__main__":
    main()
