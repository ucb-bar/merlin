"""Draw the exact π₀.₅ expert-layer region placement from the lowering audit CSV."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

SOURCE = [
    "reshape",
    "gather",
    "transpose",
    "concat",
    "other host",
    "f32_mul",
    "f32_add",
    "other VPU",
    "matmul",
    "softmax",
]
KIND = ["host", "pointwise", "pointwise_math", "reduction", "contraction", "softmax"]
DEST = ["Host C", "VPU", "MXU0"]
COLORS = {"Host C": "#AEB7BB", "VPU": "#528D85", "MXU0": "#26749A"}


def source(row: dict[str, str]) -> str:
    op, kind = row["source_op"], row["region_kind"]
    if op in SOURCE[:4]:
        return op
    if kind == "host":
        return "other host"
    if op in ("f32_mul", "f32_add"):
        return op
    if kind in ("pointwise_math", "reduction"):
        return "other VPU"
    if kind == "contraction":
        return "matmul"
    if kind == "finite_guarded_additive_softmax":
        return "softmax"
    raise ValueError((op, kind))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory exists")
    args.out.mkdir(parents=True)
    with args.audit.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 179:
        raise ValueError("expected the retained 179-region expert-layer compile")

    def kind(row):
        return "softmax" if row["region_kind"] == "finite_guarded_additive_softmax" else row["region_kind"]

    def dest(row):
        return "Host C" if row["placement"] == "host" else row["selected_compute_unit"]

    src_count = Counter(source(row) for row in rows)
    kind_count = Counter(kind(row) for row in rows)
    dst_count = Counter(dest(row) for row in rows)
    left = Counter((source(row), kind(row)) for row in rows)
    right = Counter((kind(row), dest(row)) for row in rows)
    assert sum(src_count.values()) == sum(kind_count.values()) == sum(dst_count.values()) == 179
    fig, ax = plt.subplots(figsize=(12.3, 5.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    xs = (0.12, 0.51, 0.88)
    top, bottom, gap = 0.955, 0.045, 0.009

    def positions(names, counts):
        scale = (top - bottom - gap * (len(names) - 1)) / sum(counts.values())
        cursor = top
        result = {}
        for name in names:
            height = counts[name] * scale
            result[name] = (cursor - height, cursor)
            cursor -= height + gap
        return result

    pos = [positions(SOURCE, src_count), positions(KIND, kind_count), positions(DEST, dst_count)]

    def ribbon(x0, y0, y1, x1, z0, z1, color):
        dx = (x1 - x0) * 0.39
        vertices = [
            (x0, y0),
            (x0 + dx, y0),
            (x1 - dx, z0),
            (x1, z0),
            (x1, z1),
            (x1 - dx, z1),
            (x0 + dx, y1),
            (x0, y1),
            (x0, y0),
        ]
        codes = [
            MPath.MOVETO,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.LINETO,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.CLOSEPOLY,
        ]
        ax.add_patch(PathPatch(MPath(vertices, codes), facecolor=color, edgecolor="none", alpha=0.41))

    for step, (starts, ends, pair_count, counts0, counts1) in enumerate(
        [
            (SOURCE, KIND, left, src_count, kind_count),
            (KIND, DEST, right, kind_count, dst_count),
        ]
    ):
        spent0, spent1 = defaultdict(float), defaultdict(float)
        for start in starts:
            for end in ends:
                count = pair_count[start, end]
                if not count:
                    continue
                a, b = pos[step][start]
                c, d = pos[step + 1][end]
                h0 = (b - a) * count / counts0[start]
                h1 = (d - c) * count / counts1[end]
                y0, y1 = b - spent0[start], b - spent0[start] - h0
                z0, z1 = d - spent1[end], d - spent1[end] - h1
                spent0[start] += h0
                spent1[end] += h1
                target = (
                    dest(next(row for row in rows if (source(row), kind(row)) == (start, end))) if step == 0 else end
                )
                ribbon(xs[step] + 0.012, y0, y1, xs[step + 1], z0, z1, COLORS[target])

    labels = [
        {"other host": "other host ops", "other VPU": "div / rsqrt / reduction", "softmax": "masked softmax"},
        {"host": "host regions", "pointwise_math": "math", "contraction": "GEMM", "softmax": "masked softmax"},
        {},
    ]
    for col, (names, counts) in enumerate(zip((SOURCE, KIND, DEST), (src_count, kind_count, dst_count), strict=True)):
        for name in names:
            y0, y1 = pos[col][name]
            color = (
                COLORS[name]
                if col == 2
                else "#26749A"
                if name in ("matmul", "contraction")
                else "#528D85"
                if name in ("f32_mul", "f32_add", "other VPU", "pointwise", "pointwise_math", "reduction", "softmax")
                else "#AEB7BB"
            )
            ax.add_patch(Rectangle((xs[col], y0), 0.012, max(y1 - y0, 0.003), facecolor=color, edgecolor="none"))
            text = f"{labels[col].get(name, name)}  {counts[name]}"
            ax.text(
                xs[col] + 0.019 if col < 2 else xs[col] - 0.012,
                (y0 + y1) / 2,
                text,
                va="center",
                ha="left" if col < 2 else "right",
                fontsize=9.4,
                color="#172329",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.4},
            )
    for x, label in zip(xs, ("Source operation", "Merlin region", "Generated placement"), strict=True):
        ax.text(x, 1.015, label, fontsize=11, fontweight="bold", color="#172329")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.91, bottom=0.03)
    for extension in ("pdf", "png"):
        fig.savefig(args.out / f"pi05_expert_region_flow.{extension}", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
