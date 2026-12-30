"""Plot comparable service demands and observed occupancy without adding intervals."""

import csv
from collections import defaultdict


def render(directory, *, tiers=None):
    import matplotlib.pyplot as plt

    def table(name):
        with (directory / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    def identity(row):
        return row["tier"], row["program"]

    rows = [r for r in table("programs") if r["service_fraction"] and (tiers is None or r["tier"] in tiers)]
    if not rows:
        raise ValueError("no measured programs with a service model")
    units = defaultdict(dict)
    for u in table("units"):
        units[identity(u)][u["unit"]] = u
    streams = table("streams")
    compute = {identity(s): s for s in streams if s["stream"] == "compute"}
    _rooflines(directory, {identity(r): r for r in rows}, streams)
    rows.sort(key=lambda r: float(r["service_memory_to_compute"] or 0))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), layout="constrained")
    rate, demand, roof, activity = axes.flat
    for label, predicate, color in [
        ("Compute", lambda r: r["service_limit"] == "compute", "#247c9b"),
        ("Traffic", lambda r: r["service_limit"] != "compute", "#c46828"),
    ]:
        group = [
            r for r in rows if predicate(r) and float(r["dram_macs_per_byte"] or 0) > 0
        ]
        if group:
            rate.scatter(
                [float(r["dram_macs_per_byte"]) for r in group],
                [float(r["macs_per_cycle"]) for r in group],
                s=27,
                label=label,
                c=color,
            )
    rate.set(
        xscale="log",
        yscale="log",
        xlabel="Useful MAC / total DRAM byte",
        ylabel="Useful MAC / cycle",
        title="A    Achieved rate by largest rated demand",
    )
    if rate.collections:
        rate.legend(frameon=False)
    x = list(range(1, len(rows) + 1))

    def ratio(r):
        return float(
            compute.get(identity(r), {}).get("service_cycles") or "nan"
        ) / float(r["cycles"])

    demand.plot(x, [100 * ratio(r) for r in rows], ".-", label="Padded compute")
    demand.plot(
        x,
        [100 * ratio(r) * float(r["service_memory_to_compute"] or "nan") for r in rows],
        ".-",
        label="Largest rated transfer",
    )
    demand.set(title="B    Ideal service time", ylabel="Fraction of window (%)")
    demand.legend(frameon=False)
    for key, label in (
        ("macs_per_cycle", "Achieved"),
        ("service_macs_per_cycle", "Ideal"),
        ("p95_macs_per_cycle", "Empirical p95"),
    ):
        if any(r[key] for r in rows):
            roof.plot(x, [float(r[key] or "nan") for r in rows], ".-", label=label)
    roof.set(
        yscale="log",
        title="C    Roof adjusted for each workload",
        ylabel="Useful MAC / cycle",
    )
    roof.legend(frameon=False)
    for unit, label in (
        ("cpu.issue", "CPU issue"),
        ("load.command_inflight", "Load in flight"),
        ("store.command_inflight", "Store in flight"),
        ("execute.feed", "Execute feed"),
    ):
        activity.plot(
            x,
            [
                100
                * float(
                    units[identity(r)].get(unit, {}).get("active_fraction") or "nan"
                )
                for r in rows
            ],
            ".-",
            label=label,
        )
    activity.set(
        title="D    Activity can overlap", ylabel="Active cycles (%)", ylim=(0, 105)
    )
    activity.legend(frameon=False, ncol=2, fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=0.16)
        if ax is not rate:
            ax.set_xlabel("Case rank by transfer / compute service time")
    fig.suptitle("Annotated Spike   /   scoped model estimates", fontsize=15)
    for suffix in ("pdf", "png"):
        fig.savefig(directory / ("activity." + suffix), dpi=160)
    plt.close(fig)
    (directory / "order.txt").write_text(
        "".join(f"{i}  {r['tier']}  {r['program']}\n" for i, r in zip(x, rows))
    )


def _rooflines(directory, programs, streams):
    """Plot each rated port separately. Never sum traffic at different boundaries."""
    import math
    import matplotlib.pyplot as plt
    from merlin.oot.grading.measurement import FIRST_PROTOCOL, WARM_PROTOCOL

    panels = defaultdict(list)
    for s in streams:
        r = programs.get((s["tier"], s["program"]))
        if not r or s["unit"] != "B" or r["service_outside_envelope"] == "True":
            continue
        x = float(s["macs_per_byte"] or 0)
        y = float(r["macs_per_cycle"] or 0)
        bw = float(s["capacity_per_cycle"] or 0)
        peak = float(r["peak_macs_per_cycle"] or 0)
        if min(x, y, bw, peak) > 0:
            panels[s["stream"], bw, peak].append((x, y, float(r["service_macs_per_cycle"]), r["invocation_protocol"]))
    if not panels:
        return
    cols = min(2, len(panels))
    fig, axes = plt.subplots(math.ceil(len(panels) / cols), cols, squeeze=False,
                             figsize=(5.4 * cols, 3.6 * math.ceil(len(panels) / cols)), layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, ((name, bw, peak), points) in zip(axes.flat, sorted(panels.items())):
        ax.set_visible(True)
        ridge = peak / bw
        xs = [x for x, *_ in points]
        left, right = min(min(xs), ridge) / 1.5, max(max(xs), ridge) * 1.5
        ax.plot([left, ridge, right], [left * bw, peak, peak], color="#314353", lw=1.5,
                label=f"{bw:g} B/cycle · peak {peak:g}")
        for x, y, bound, _ in points:
            ax.vlines(x, y, bound, color="#aab9c2", linewidth=.8, alpha=.7)
        ax.scatter(xs, [p[2] for p in points], marker="_", c="#637786", s=30, label="Joint ceiling")
        for protocol, label, color, marker in (
            (FIRST_PROTOCOL, "First call", "#007684", "o"),
            (WARM_PROTOCOL, "After warmup", "#c45720", "^"),
            (None, "Other protocol", "#534382", "s"),
        ):
            subset = [(x, y) for x, y, _, mode in points
                      if (mode if mode in (FIRST_PROTOCOL, WARM_PROTOCOL) else None) == protocol]
            if subset:
                ax.scatter(*zip(*subset), s=19, marker=marker, color=color, label=label)
        ax.set(xscale="log", yscale="log", xlabel=f"Useful MAC / byte · {name}", ylabel="Useful MAC / cycle")
        ax.grid(alpha=.16)
        ax.legend(loc="upper left", fontsize=8, framealpha=.92, edgecolor="none")
    for suffix in ("pdf", "png"):
        fig.savefig(directory / ("roofline." + suffix), dpi=160)
    plt.close(fig)
