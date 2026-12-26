"""Plot comparable service demands and observed occupancy without adding intervals."""

import csv
from collections import defaultdict


def render(directory):
    import matplotlib.pyplot as plt

    def table(name):
        with (directory / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    def identity(row):
        return row["tier"], row["program"]

    rows = [r for r in table("programs") if r["service_fraction"]]
    if not rows:
        raise ValueError("no measured programs with a service model")
    units = defaultdict(dict)
    for u in table("units"):
        units[identity(u)][u["unit"]] = u
    compute = {identity(s): s for s in table("streams") if s["stream"] == "compute"}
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
