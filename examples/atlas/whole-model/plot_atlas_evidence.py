"""Plot all retained one-axis shape measurements and modeled unit occupancy.

Inputs are explicit artifact paths. The PDF plots are vector; PNG copies are
for slide import. No missing layer or unit measurement is filled in.
"""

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

BLUE = "#26749A"
ORANGE = "#C78332"
GREEN = "#548D74"
PURPLE = "#806FA4"
GRAY = "#8D979C"
INK = "#172329"
AXIS_COLOR = {"baseline": INK, "M": BLUE, "N": ORANGE, "K": GREEN}
UNIT_CLASS = {
    "MXU0": "MatrixExecutionUnitSystolic",
    "MXU1": "MatrixExecutionUnitInner",
    "VPU": "VectorExecutionUnit",
    "XLU": "CrossLaneExecutionUnit",
    "DMA": "DmaExecutionUnit",
    "LSU": "LoadStoreUnit",
    "Scalar": "ScalarExecutionUnit",
}


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, out: Path, stem: str) -> None:
    for extension in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{extension}", dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def shape_rows(package: Path) -> list[tuple[str, list[tuple[str, str, int]]]]:
    gemm = csv_rows(package / "measured_shape_sweep.csv")
    score = csv_rows(package / "measured_attention_score_sweep.csv")
    patch = csv_rows(package / "measured_patch_matrix_shape_factors.csv")
    groups: list[tuple[str, list[tuple[str, str, int]]]] = []

    def add(title: str, data: list[dict[str, str]], get) -> None:
        seen = set()
        points = []
        for row in data:
            shape, axis, value, cycles = get(row)
            if shape in seen:
                continue
            seen.add(shape)
            points.append((axis, f"{axis}{value}" if axis != "baseline" else "source", cycles))
        if not points or points[0][0] != "baseline":
            raise ValueError(f"missing baseline for {title}")
        groups.append((title, points))

    add(
        "π₀.₅ expert gate GEMM · 50×4096×1024",
        gemm,
        lambda r: (
            r["source_shape"],
            "baseline" if r["baseline"] == "True" else r["axis"],
            r["dimension"],
            int(r["model_cycles"]),
        ),
    )
    for anchor, title in (
        ("gemma_decode_score", "Gemma decode QK · 1×160×256"),
        ("pi05_expert_score", "π₀.₅ expert QK · 50×1018×256"),
        ("pi05_vision_score", "π₀.₅ vision QK · 256×256×72"),
    ):
        add(
            title,
            [r for r in score if r["anchor"] == anchor],
            lambda r: (
                f"{r['shape_m']}×{r['shape_n']}×{r['shape_k']}",
                r["axis"],
                r["shape_" + r["axis"].lower()] if r["axis"] != "baseline" else "",
                int(r["model_cycles"]),
            ),
        )
    add(
        "π₀.₅ patch matrix · 256×1152×588",
        patch,
        lambda r: (
            f"{r['shape_m']}×{r['shape_n']}×{r['shape_k']}",
            "baseline" if r["factor"] == "source" else r["factor"][0],
            r["factor"][1:] if r["factor"] != "source" else "",
            int(r["model_cycles"]),
        ),
    )
    if sum(len(points) for _, points in groups) != 30:
        raise ValueError("expected all 30 unique retained one-axis measurements")
    return groups


def plot_shapes(package: Path, out: Path) -> None:
    groups = shape_rows(package)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(5, 1, figsize=(11.5, 7.8), sharey=True)
    for ax, (title, points) in zip(axes, groups, strict=True):
        base = points[0][2]
        xx = np.arange(len(points))
        yy = [100 * cycles / base for _, _, cycles in points]
        ax.axhline(100, color="#CAD0D3", linewidth=1, zorder=0)
        ax.scatter(xx, yy, c=[AXIS_COLOR[axis] for axis, _, _ in points], s=48, zorder=2)
        previous_axis = points[0][0]
        for x, (axis, _, _) in enumerate(points[1:], start=1):
            if axis != previous_axis:
                ax.axvline(x - 0.5, color="#E0E5E7", linewidth=0.8, zorder=0)
            previous_axis = axis
        for x, (_, _, cycles), y in zip(xx, points, yy, strict=True):
            ax.annotate(
                f"{cycles / 1e6:.3f}M" if cycles >= 1e6 else f"{cycles / 1e3:.1f}k",
                (x, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7.4,
            )
        ax.set_xticks(xx, [label for _, label, _ in points], fontsize=8)
        ax.set_xlim(-0.35, max(7.5, len(points) - 0.45))
        ax.set_ylim(84, 225)
        ax.set_yticks([100, 150, 200])
        ax.set_ylabel("cycles / source\nshape (%)", fontsize=8)
        ax.text(-0.02, 1.04, title, transform=ax.transAxes, fontsize=9.8, fontweight="bold", color=INK)
        ax.grid(axis="y", color="#E9ECEE", linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0)
    fig.subplots_adjust(hspace=0.79, left=0.09, right=0.99, top=0.97, bottom=0.07)
    save(fig, out, "shape_sweeps_all_30")


def plot_units(args, out: Path) -> None:
    probe = json.loads(args.patch_probe.read_text())
    soft = json.loads(args.softmax_receipt.read_text())
    sample_rows = [
        ("π patch tile MXU0\n32×32×588", probe["mxu0_same_tile_model"]["samples"][-1]),
        ("π patch tile MXU1\n32×32×588", probe["samples"][-1]),
        ("π expert softmax VPU\n400×1018", soft),
    ]
    if args.q_receipt:
        q = json.loads(args.q_receipt.read_text())["samples"][-1]
        sample_rows.insert(0, ("π Q projection MXU0\n50×2048×1024", q))
    curve = json.loads(args.memory_curve.read_text())
    if hashlib.sha256(args.memory_curve.read_bytes()).hexdigest() != soft["memory_curve_sha256"]:
        raise ValueError("memory curve differs from softmax receipt")
    peak_mb_s = max(point[0] for series in curve["curves"].values() for point in series)
    peak_bytes_cycle = peak_mb_s / (curve["frequencyGHz"] * 1000)
    units = list(UNIT_CLASS)
    matrix = np.zeros((len(sample_rows), len(units)))
    dram = []
    cycles = []
    for i, (_, sample) in enumerate(sample_rows):
        duration = sample.get("device_cycles", sample.get("device_model_cycles"))
        cycles.append(duration)
        counters = sample["unit_busy_cycles"]
        for j, unit in enumerate(units):
            matrix[i, j] = 100 * counters[UNIT_CLASS[unit]] / duration
        if "dma_bytes_by_operand" in sample:
            byte_count = sum(sample["dma_bytes_by_operand"].values())
        else:
            byte_count = sample["dma_load_bytes"] + sample["dma_store_bytes"]
        dram.append(100 * byte_count / duration / peak_bytes_cycle)
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.5, 2.3 + 0.53 * len(sample_rows)), gridspec_kw={"width_ratios": [7, 1.25]}
    )
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("unit", ["#F3F6F7", "#B3D4DC", BLUE])
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.1f}" if value else "0",
                ha="center",
                va="center",
                color="white" if value > 60 else INK,
                fontsize=9.3,
            )
    labels = [name + f"\n{cyc:,} cycles" for (name, _), cyc in zip(sample_rows, cycles, strict=True)]
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xticks(range(len(units)), units, fontsize=9.5)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("npu_model unit busy cycles / device cycles (%)", fontsize=9.2)
    bx.barh(range(len(dram)), dram, color=GRAY, height=0.69)
    bx.set_xlim(0, 110)
    bx.invert_yaxis()
    bx.set_yticks([])
    bx.set_xticks([0, 50, 100])
    bx.set_xlabel("DRAM effective\nBW / peak (%)", fontsize=8.8)
    bx.spines[:].set_visible(False)
    bx.tick_params(length=0)
    for i, value in enumerate(dram):
        bx.text(min(value + 2, 98), i, f"{value:.1f}", va="center", fontsize=9, color=INK)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.94, bottom=0.18, wspace=0.22)
    save(fig, out, "model_unit_busy_and_dram")
    (out / "model_unit_busy_and_dram.json").write_text(
        json.dumps(
            {
                "units": units,
                "rows": [
                    {
                        "label": label,
                        "device_cycles": cyc,
                        "unit_busy_percent": {unit: float(matrix[i, j]) for j, unit in enumerate(units)},
                        "dram_effective_bandwidth_percent_of_calibrated_peak": dram[i],
                    }
                    for i, ((label, _), cyc) in enumerate(zip(sample_rows, cycles, strict=True))
                ],
                "peak_mb_s": peak_mb_s,
                "peak_bytes_per_cycle": peak_bytes_cycle,
                "memory_curve_sha256": hashlib.sha256(args.memory_curve.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--patch-probe", type=Path, required=True)
    parser.add_argument("--softmax-receipt", type=Path, required=True)
    parser.add_argument("--q-receipt", type=Path)
    parser.add_argument("--memory-curve", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory exists")
    args.out.mkdir(parents=True)
    plot_shapes(args.package, args.out)
    plot_units(args, args.out)


if __name__ == "__main__":
    main()
