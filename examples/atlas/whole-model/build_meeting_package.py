"""Build a reproducible Gemma/pi0.5 Atlas bringup meeting package.

The input directory is the managed task's .tmp directory. Every figure states
the evidence tier it depicts; compiler launch plans are never plotted as
measured cycles, and source logical bytes are never called device traffic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

INPUTS = {
    "demand": "shape-demand-v2/shape-demand.json",
    "matrix": "shape_coverage_matrix-v4.json",
    "ledger": "latency-utilization-ledger-v4/ledger.json",
    "gemm_ablation": "gemm-ablation-v1/ablation.json",
    "attention_ablation": "attention-ablation-v1/ablation.json",
    "action_scale": "pi05_action_scale_ablation-v1.json",
    "vision_scale": "pi05_vision_scale_ablation-v1.json",
    "gemma_projection": "gemma-decode-complete-v4.json",
    "pi_projection": "pi05-expert-complete-v4.json",
    "gemma_prefill_application": "gemma-prefill-application-v4.json",
    "gemma_decode_application": "gemma-decode-application-v1.json",
    "pi_application": "pi05-application-v1.json",
    "gemma_one_layer_frontend": "gemma-one-layer-decode-frontend-v1.json",
    "gemma_one_layer_application": "gemma-one-layer-decode-app-v1.json",
    "pi_one_layer_frontend": "pi05-one-expert-layer-frontend-v1.json",
    "pi_one_layer_application": "pi05-one-expert-layer-app-v1.json",
}

PHASES = ("gemma/prefill", "gemma/decode", "pi05/prefix", "pi05/denoise_step")
PHASE_LABELS = ("Gemma prefill", "Gemma decode ×32", "π₀.₅ prefix", "π₀.₅ denoise ×10")
PHASE_COLORS = ("#355c7d", "#6c5b7b", "#c06c84", "#f67280")
FAMILY_COLORS = {"gemm": "#3569a8", "attention": "#e38c3b", "conv_patch": "#698f62"}


def read_inputs(root: Path) -> tuple[dict, dict]:
    data, checksums = {}, {}
    for name, relative in INPUTS.items():
        path = root / relative
        raw = path.read_bytes()
        data[name] = json.loads(raw)
        checksums[name] = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}
    contracts = {
        data[key]["source_contract_sha256"]
        for key in ("demand", "matrix", "ledger", "gemm_ablation", "attention_ablation")
    }
    if len(contracts) != 1:
        raise ValueError(f"source contracts disagree: {sorted(contracts)}")
    if len(data["demand"]["rows"]) != data["matrix"]["structural_rows"]:
        raise ValueError("shape demand and coverage matrix have different row counts")
    if any(op["phase"] not in PHASES for op in data["ledger"]["operations"]):
        raise ValueError("ledger contains an unexpected phase")
    for key in ("gemma_projection", "pi_projection"):
        profile = data[key]
        if profile["operand_kind"] != "deterministic_synthetic_admitted_e4m3; not model accuracy":
            raise ValueError(f"{key} no longer matches the documented operand scope")
        if profile["memory_contract"]["backend"] != "CurveMemoryBackend":
            raise ValueError(f"{key} uses a different memory backend")
        if profile["memory_contract"]["numerics"] != "rtl":
            raise ValueError(f"{key} does not use RTL numeric mode")
        if profile["memory_contract"]["curve_sha256"] != (
            "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        ):
            raise ValueError(f"{key} uses a different calibrated DMA curve")
        if profile["rtl_status"] != "unverified":
            raise ValueError(f"{key} RTL status changed; update the meeting brief")
    for frontend, application in (
        ("gemma_one_layer_frontend", "gemma_one_layer_application"),
        ("pi_one_layer_frontend", "pi_one_layer_application"),
    ):
        if data[frontend]["linalg_sha256"] != data[application]["linalg_sha256"]:
            raise ValueError(f"{frontend} and {application} refer to different Linalg bytes")
        if data[application]["model_execution"] or data[application]["numerical_qualification"]:
            raise ValueError(f"{application} is no longer purely diagnostic")
    return data, checksums


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.18,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def workload_figure(data: dict, out: Path) -> None:
    rows = data["demand"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = list(range(len(PHASES)))
    bottom = [0.0] * len(PHASES)
    for family in ("gemm", "attention", "conv_patch"):
        vals = [
            sum(row["flops"] or 0 for row in rows if row["phase"] == phase and row["family"] == family) / 1e12
            for phase in PHASES
        ]
        axes[0].bar(x, vals, bottom=bottom, label=family, color=FAMILY_COLORS[family])
        bottom = [a + b for a, b in zip(bottom, vals)]
    axes[0].set_ylabel("Known source arithmetic (TFLOPs / planned workload)")
    axes[0].legend(frameon=False)
    axes[0].set_title("Matrix/patch arithmetic by phase")
    families = ("gemm", "attention", "rmsnorm", "residual_add", "rope", "conv_patch")
    width = 0.12
    for i, family in enumerate(families):
        vals = [
            sum(row["calls"] for row in rows if row["phase"] == phase and row["family"] == family) for phase in PHASES
        ]
        axes[1].bar([j + (i - 2.5) * width for j in x], vals, width, label=family)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("Planned source-family calls (log scale)")
    axes[1].set_title("Repeated work by family")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    for ax in axes:
        ax.set_xticks(x, PHASE_LABELS, rotation=22, ha="right")
    fig.suptitle("Source-derived workload composition; no Atlas execution implied")
    fig.tight_layout()
    save(fig, out / "01_workload_composition")


def shape_figure(data: dict, out: Path) -> None:
    rows = [r for r in data["demand"]["rows"] if r["family"] == "gemm"]
    fig, ax = plt.subplots(figsize=(10.5, 7))
    for phase, label, color in zip(PHASES, PHASE_LABELS, PHASE_COLORS):
        selected = [r for r in rows if r["phase"] == phase]
        if not selected:
            continue
        ax.scatter(
            [r["geometry"]["M"] for r in selected],
            [r["geometry"]["N"] for r in selected],
            s=[max(22, min(500, 14 * math.sqrt(r["calls"]))) for r in selected],
            c=color,
            label=label,
            alpha=0.72,
            edgecolors="black",
            linewidths=0.3,
        )
    ax.set(xscale="log", yscale="log", xlabel="GEMM M (tokens / rows)", ylabel="GEMM N (output channels)")
    ax.legend(frameon=False)
    ax.set_title(
        f"All {len(rows)} source-derived GEMM family rows\n"
        "Bubble area reflects planned call count; K remains in the CSV"
    )
    fig.tight_layout()
    save(fig, out / "02_gemm_shape_distribution")

    attn = [r for r in data["demand"]["rows"] if r["family"] == "attention"]
    conv = [r for r in data["demand"]["rows"] if r["family"] == "conv_patch"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for phase, label, color in zip(PHASES, PHASE_LABELS, PHASE_COLORS):
        selected = [r for r in attn if r["phase"] == phase]
        axes[0].scatter(
            [r["geometry"]["query_tokens"] for r in selected],
            [r["geometry"]["key_tokens"] for r in selected],
            s=[max(40, min(450, 20 * math.sqrt(r["calls"]))) for r in selected],
            color=color,
            label=label,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.3,
        )
    axes[0].set(xscale="log", yscale="log", xlabel="Query length", ylabel="Key length")
    axes[0].set_title("Source-derived attention requests\nFull attention is not compiled")
    axes[0].legend(frameon=False, fontsize=8)
    if len(conv) != 1:
        raise ValueError("expected one π₀.₅ patch-convolution shape row")
    c = conv[0]
    g = c["geometry"]
    axes[1].axis("off")
    axes[1].text(
        0.05,
        0.78,
        "π₀.₅ vision patch convolution\n\n"
        f"{c['calls']} calls · input {g['input_channels']}×{g['input_height']}×{g['input_width']}\n"
        f"{g['output_channels']} output channels · {g['kernel'][0]}×{g['kernel'][1]} kernel\n"
        f"output {g['output_height']}×{g['output_width']}\n\n"
        "Compiler status: unsupported semantics\nNo Atlas convolution latency",
        transform=axes[1].transAxes,
        va="top",
        fontsize=12,
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f1f4f7", "edgecolor": "#cbd5df"},
    )
    fig.tight_layout()
    save(fig, out / "03_attention_and_convolution_shapes")


def ablation_figure(cases: list[dict], title: str, filename: str, out: Path) -> None:
    anchors = list(dict.fromkeys(row["anchor"] for row in cases))
    axes_names = ("M", "N", "K")
    fig, axes = plt.subplots(len(anchors), 3, figsize=(14, max(6, 2.65 * len(anchors))), squeeze=False)
    for i, anchor in enumerate(anchors):
        baseline = next(r for r in cases if r["anchor"] == anchor and r["axis"] == "baseline")
        for j, axis in enumerate(axes_names):
            ax = axes[i][j]
            selected = sorted(
                (r for r in cases if r["anchor"] == anchor and r["axis"] == axis), key=lambda r: r["value"]
            )
            x = [r["value"] for r in selected]
            y = [r["launch_count"] for r in selected]
            if selected:
                ax.plot(x, y, marker="o", color="#3569a8", linewidth=1.7)
            ax.axhline(baseline["launch_count"], color="#e38c3b", linestyle="--", linewidth=1)
            ax.axvline(baseline["shape"][j], color="#777", linestyle=":", linewidth=1)
            ax.set_title(f"{anchor.replace('_', ' ')} · {axis}", fontsize=10)
            ax.set_xlabel(f"{axis} dimension")
            ax.set_ylabel("Planned launches / call")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    fig.suptitle(title + "\nDiagnostic compiler plans; no cycle measurements", y=1.01)
    fig.tight_layout()
    save(fig, out / filename)


def scale_figure(data: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharex="col")
    for column, (key, title) in enumerate(
        (("action_scale", "π₀.₅ action projection"), ("vision_scale", "π₀.₅ vision patch"))
    ):
        rows = data[key]["scale_ablation"]["rows"]
        for axis, color in (("activation", "#3569a8"), ("weight", "#e38c3b")):
            selected = sorted((r for r in rows if r["axis"] == axis), key=lambda r: r["offset"])
            axes[0][column].plot(
                [r["offset"] for r in selected],
                [r["output_error"]["mean_abs"] for r in selected],
                marker="o",
                label=axis,
                color=color,
            )
            axes[1][column].plot(
                [r["offset"] for r in selected],
                [100 * r[axis]["saturation_candidates"] / r[axis]["elements"] for r in selected],
                marker="o",
                label=axis,
                color=color,
            )
        axes[0][column].set_title(title)
        axes[1][column].set_xlabel("E8M0 exponent offset from fit baseline")
        for row in axes:
            row[column].axvline(0, color="#777", linestyle=":", linewidth=1)
            row[column].legend(frameon=False)
    axes[0][0].set_ylabel("Output mean absolute error")
    axes[1][0].set_ylabel("Saturation candidates (% of changed operand)")
    fig.suptitle(
        "Format-only scale sensitivity; ideal float math after E4M3 unpack\n"
        "One seeded action vector / one public image; no Atlas model accuracy"
    )
    fig.tight_layout()
    save(fig, out / "06_operand_scale_sensitivity")


def profile_figure(data: dict, out: Path) -> None:
    profiles = (data["gemma_projection"], data["pi_projection"])
    labels = ("Gemma decode gate", "π₀.₅ expert gate")
    warm = [p["samples"][1] for p in profiles]
    if any(len(p["samples"]) != 2 for p in profiles):
        raise ValueError("expected first and warm samples")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    x = list(range(2))
    cycles = [s["device_cycles"] / 1e6 for s in warm]
    bounds = [s["resource_bound_cycles"] / 1e6 for s in warm]
    axes[0].bar(x, cycles, color="#3569a8", label="Observed model cycles")
    axes[0].bar(x, bounds, color="#e38c3b", label="DRAM resource bound")
    axes[0].set_ylabel("Millions of npu_model cycles")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(x, [s["dma_load_bytes"] / 1e6 for s in warm], color="#3569a8", label="Load")
    axes[1].bar(
        x,
        [s["dma_store_bytes"] / 1e6 for s in warm],
        bottom=[s["dma_load_bytes"] / 1e6 for s in warm],
        color="#e38c3b",
        label="Store",
    )
    axes[1].set_ylabel("Actual DMA bytes (MB)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].bar(
        [i - 0.18 for i in x],
        [100 * s["resource_bound_utilization"] for s in warm],
        0.35,
        color="#e38c3b",
        label="Resource bound / cycles",
    )
    axes[2].bar(
        [i + 0.18 for i in x],
        [100 * s["mxu0_peak_fraction"] for s in warm],
        0.35,
        color="#3569a8",
        label="Useful MXU0 peak",
    )
    axes[2].set_ylabel("Fraction (%)")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")
    for ax in axes:
        ax.set_xticks(x, labels, rotation=20, ha="right")
    fig.suptitle(
        "Complete-shape diagnostic projections on pinned npu_model\n"
        "Synthetic E4M3 inputs; warm sample; calibrated curve; no host/RTL cycles"
    )
    fig.tight_layout()
    save(fig, out / "07_measured_projection_profiles")


def readiness_figure(data: dict, out: Path) -> None:
    cases = data["matrix"]["compiler_cases"]
    rows = [
        (
            "GEMM geometries",
            f"{cases['gemm_source_derived']}/{cases['gemm_source_derived']}",
            "Diagnostic body compilation",
        ),
        (
            "Q·Kᵀ matrix geometries",
            f"{cases['attention_matrix_observed']}/{cases['attention_matrix_observed']}",
            "Diagnostic score body only",
        ),
        ("π₀.₅ patch convolution", "0/1", cases["patch_convolution"]),
    ]
    for name, key in (
        ("Gemma prefill application", "gemma_prefill_application"),
        ("Gemma decode application", "gemma_decode_application"),
        ("π₀.₅ application", "pi_application"),
        ("Gemma one-layer model", "gemma_one_layer_application"),
        ("π₀.₅ expert layer", "pi_one_layer_application"),
    ):
        rows.append((name, "0/1", data[key]["status"]))
    layers = data["ledger"]["layers"]
    measured = sum(row["full_layer_latency_cycles"] is not None for row in layers)
    rows.append(("Measured composed layers", f"{measured}/{len(layers)}", "Source-equivalent cycles + utilization"))
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=("Evidence stage", "Accepted / total", "Meaning or first status"),
        cellLoc="left",
        colLoc="left",
        colWidths=(0.39, 0.17, 0.44),
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.75)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#ccd3db")
        cell.set_facecolor("#355c7d" if r == 0 else "#f1f4f7" if r % 2 else "white")
        if r == 0:
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
    fig.suptitle(
        "Atlas model readiness: different denominators and evidence tiers\nCompilation is not execution", y=0.98
    )
    fig.tight_layout()
    save(fig, out / "09_compiler_and_layer_readiness")


def operand_figure(operand_csv: Path, out: Path) -> int:
    bins = ("<1 KiB", "1–64 KiB", "64 KiB–1 MiB", "1–64 MiB", "≥64 MiB", "unknown")
    by_phase_and_size = Counter()
    by_phase_and_dtype = Counter()
    rows = 0
    with operand_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            if row["phase"] not in PHASES:
                raise ValueError(f"unexpected operand phase: {row['phase']}")
            weight = int(row["workload_repetitions"])
            if row["logical_bytes_per_call"]:
                size = int(row["logical_bytes_per_call"])
                slot = 0 if size < 1024 else 1 if size < 65536 else 2 if size < 1048576 else 3 if size < 67108864 else 4
            else:
                slot = 5
            by_phase_and_size[(row["phase"], bins[slot])] += weight
            by_phase_and_dtype[(row["phase"], row["dtype"])] += weight
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    x = list(range(len(PHASES)))
    bottom = [0] * len(PHASES)
    colors = ("#33658a", "#86bbd8", "#758e4f", "#f6ae2d", "#f26419", "#888888")
    for size_bin, color in zip(bins, colors):
        vals = [by_phase_and_size[(p, size_bin)] for p in PHASES]
        axes[0].bar(x, vals, bottom=bottom, label=size_bin, color=color)
        bottom = [a + b for a, b in zip(bottom, vals)]
    axes[0].set_ylabel("Input/output edges × workload repetitions")
    axes[0].set_title("Source operand size per call")
    axes[0].legend(frameon=False, fontsize=8)
    bottom = [0] * len(PHASES)
    dtypes = sorted({dtype for _, dtype in by_phase_and_dtype})
    for dtype, color in zip(dtypes, ("#355c7d", "#c06c84", "#f67280", "#6c5b7b", "#698f62", "#e38c3b")):
        vals = [by_phase_and_dtype[(p, dtype)] for p in PHASES]
        axes[1].bar(x, vals, bottom=bottom, label=dtype, color=color)
        bottom = [a + b for a, b in zip(bottom, vals)]
    axes[1].set_ylabel("Input/output edges × workload repetitions")
    axes[1].set_title("Source operand dtype")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x, PHASE_LABELS, rotation=22, ha="right")
    fig.suptitle(
        "Observed FX operand edges; views and reused weights count repeatedly\n"
        "Source logical extents are not measured device DMA traffic"
    )
    fig.tight_layout()
    save(fig, out / "08_operand_size_and_dtype")
    return rows


def write_csvs(data: dict, out: Path, evidence_root: Path) -> None:
    with (out / "shape_demand.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "phase",
                "family",
                "role",
                "calls",
                "geometry_json",
                "source_dtype",
                "known_flops",
                "source_logical_bytes",
                "kernel_library_coverage",
            )
        )
        for r in data["demand"]["rows"]:
            writer.writerow(
                (
                    r["phase"],
                    r["family"],
                    r["role"],
                    r["calls"],
                    json.dumps(r["geometry"], sort_keys=True),
                    r["source_dtype"],
                    r["flops"],
                    r["source_logical_bytes"],
                    r["kernel_library_coverage"],
                )
            )
    with (out / "layers.csv").open("w", newline="") as f:
        fields = list(data["ledger"]["layers"][0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data["ledger"]["layers"])
    shutil.copyfile(evidence_root / "latency-utilization-ledger-v4/operands.csv", out / "operands.csv")


def write_index(out: Path) -> None:
    captions = (
        ("01_workload_composition", "Source-derived workload composition"),
        ("02_gemm_shape_distribution", "GEMM M/N shape distribution"),
        ("03_attention_and_convolution_shapes", "Attention and patch-convolution shapes"),
        ("04_gemm_ablation", "Diagnostic GEMM launch boundaries"),
        ("05_attention_ablation", "Diagnostic attention-score launch boundaries"),
        ("06_operand_scale_sensitivity", "Format-only operand-scale sensitivity"),
        ("07_measured_projection_profiles", "Synthetic complete-shape npu_model projections"),
        ("08_operand_size_and_dtype", "Source operand-edge distribution"),
        ("09_compiler_and_layer_readiness", "Compiler and layer readiness"),
    )
    lines = [
        "# Atlas model bringup meeting package",
        "",
        "Gemma 2 2B and π₀.₅; see `manifest.json` for exact source and artifact SHA-256 hashes.",
        "Figures distinguish source plans, diagnostic compilation, format-only probes, and measured model cycles.",
        "No full-layer or full-model performance is claimed.",
        "",
        "## Figures",
        "",
    ]
    lines.extend(f"- [{title}]({stem}.svg) ([PNG]({stem}.png))" for stem, title in captions)
    lines.extend(
        (
            "",
            "## Tables",
            "",
            "- [Shape demand](shape_demand.csv) — weighted source-family rows and geometries.",
            "- [Layers](layers.csv) — all layer/phase rows and missing performance fields.",
            "- [Operands](operands.csv) — every observed FX input/output edge.",
            "",
            "Source logical bytes are not measured device DMA bytes. Projection cycles use synthetic E4M3 inputs.",
            "",
        )
    )
    (out / "INDEX.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="Empty output directory; omit for a versioned presentation product")
    args = parser.parse_args()
    data, checksums = read_inputs(args.evidence_root)
    product = None
    if args.out is None:
        from merlin.common.artifacts import new_product

        product = new_product(
            "presentation",
            version=1,
            target="atlas",
            notes="Gemma 2 2B and pi0.5 meeting package; source plan and diagnostic evidence, not model performance",
        )
        out = product.path
    else:
        out = args.out.resolve()
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"output directory must be empty: {out}")
        out.mkdir(parents=True, exist_ok=True)
    style()
    workload_figure(data, out)
    shape_figure(data, out)
    ablation_figure(data["gemm_ablation"]["cases"], "GEMM M/N/K shape boundaries", "04_gemm_ablation", out)
    ablation_figure(
        data["attention_ablation"]["cases"], "Attention score matrix M/N/K boundaries", "05_attention_ablation", out
    )
    scale_figure(data, out)
    profile_figure(data, out)
    readiness_figure(data, out)
    operand_csv = args.evidence_root / "latency-utilization-ledger-v4/operands.csv"
    operand_edges = operand_figure(operand_csv, out)
    write_csvs(data, out, args.evidence_root)
    write_index(out)
    checksums["operands"] = {
        "path": "latency-utilization-ledger-v4/operands.csv",
        "sha256": hashlib.sha256(operand_csv.read_bytes()).hexdigest(),
    }
    manifest = {
        "schema": "merlin.atlas_meeting_package.v1",
        "source_contract_sha256": data["ledger"]["source_contract_sha256"],
        "evidence": checksums,
        "scope": (
            "source-derived decomposition, diagnostic compiler shapes, format-only scale probes, "
            "two synthetic full-shape npu_model projection profiles"
        ),
        "observed_fx_calls": len(data["ledger"]["operations"]),
        "observed_operand_edges": operand_edges,
        "layer_phase_rows": len(data["ledger"]["layers"]),
        "measured_complete_layer_rows": sum(
            r["full_layer_latency_cycles"] is not None for r in data["ledger"]["layers"]
        ),
        "source_shape_rows": len(data["demand"]["rows"]),
        "gemm_ablation_cases": len(data["gemm_ablation"]["cases"]),
        "attention_ablation_cases": len(data["attention_ablation"]["cases"]),
        "projection_shapes_measured": 2,
        "gemma_one_layer_application_status": data["gemma_one_layer_application"]["status"],
        "pi_one_layer_application_status": data["pi_one_layer_application"]["status"],
        "numeric_mode": "rtl",
        "rtl_cycles_measured": False,
        "full_model_latency_measured": False,
    }
    manifest["artifacts"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.iterdir())
        if path.is_file() and path.name != "manifest.yaml"
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if product is not None:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name != "manifest.yaml":
                product.add_artifact(path.name)
        product.write_manifest()
    print(f"Package: {out}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "evidence"}, indent=2))


if __name__ == "__main__":
    main()
