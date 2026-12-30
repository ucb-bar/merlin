"""Rank public development measurements without changing selection or grades."""

from dataclasses import dataclass
from math import isfinite

from merlin.oot.grading.measurement import genuine_cycles


def read_traffic(activity):
    """Keep the command, device, and whole-system traffic boundaries distinct."""
    streams = activity.get("streams") or {}
    result = {}
    for name in ("dma", "device", "dram"):
        stream = streams.get(f"{name}.read") or {}
        amount = stream.get("amount")
        if stream.get("unit") == "B" and genuine_cycles(amount):
            result[name] = amount
    return result


def locality(activity):
    """Traffic ratios are diagnostic, since system reads may include host misses."""
    amounts = read_traffic(activity)
    if not {"dram", "dma"} <= amounts.keys():
        return {}
    result = {"dram_read_per_dma_read": amounts["dram"] / amounts["dma"]}
    if genuine_cycles(activity.get("useful_macs")):
        result["useful_macs_per_dram_read_byte"] = activity["useful_macs"] / amounts["dram"]
    return result


@dataclass(frozen=True)
class ServiceWindow:
    cycles: float
    demand: float
    limit: str
    crossover: float | None = None
    next_limit: str | None = None

    @property
    def attainment(self):
        return self.demand / self.cycles

    @property
    def gap(self):
        # Host work and other unavoidable overhead can be part of the gap.
        return self.cycles - self.demand

    @property
    def sensitivity(self):
        """Change in the bound if only the limiting demand shrinks to its crossover."""
        return self.demand - self.crossover if self.crossover is not None else 0


def _crossover(activity, demands, limit):
    """Hold all other rated services fixed and preserve useful work.

    A byte count alone cannot establish that any traffic can be removed.
    Only offer this what-if for streams with a known unit and rate.
    """
    stream = (activity.get("streams") or {}).get(limit) or {}
    work = activity.get("useful_macs")
    peak = (activity.get("roofline") or {}).get("peak_macs_per_cycle")
    amount, rate = stream.get("amount"), stream.get("capacity_per_cycle")
    if any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in (work, peak, amount, rate)):
        return None, None
    if stream.get("unit") != ("MAC" if limit == "compute" else "B") or amount / rate != demands[limit]:
        return None, None
    if demands.get("compute", 0) < work / peak:
        return None, None
    others = {key: value for key, value in demands.items() if key != limit}
    others["useful compute"] = work / peak
    name = max(others, key=others.get)
    if others[name] >= demands[limit]:
        return None, None
    return others[name], name


def service_window(cycles, activity):
    """Use the maximum of overlapping demands, including padding and rated transfers."""
    if not genuine_cycles(cycles) or activity.get("cycles", cycles) != cycles:
        return None
    service = activity.get("service") or {}
    if service:
        demands = service.get("service_cycles") or {}
        limit = service.get("limit")
        if service.get("outside_envelope") or not limit or limit not in demands:
            return None
    else:
        roof = activity.get("roofline") or {}
        demands = roof.get("service_lower_bounds") or {}
        limit = roof.get("limiting_service")
    if not demands or any(type(v) not in (float, int) or not isfinite(v) or v < 0 for v in demands.values()):
        return None
    if limit is None:
        limit = max(demands, key=demands.get)
    demand = max(demands.values())
    if not 0 < demand <= cycles or demands.get(limit) != demand:
        return None
    return ServiceWindow(cycles, demand, limit, *_crossover(activity, demands, limit))


def measured_window(metrics, name):
    profile = (metrics.get("profile_by_program") or {}).get(name) or {}
    if (profile.get("timing_complete") is False or name in (metrics.get("untimed") or ())
            or name in (metrics.get("lost_timing") or ())):
        return None
    return service_window((metrics.get("cycles_by_program") or {}).get(name), profile.get("activity") or {})


def ceiling_order(windows, stalls=None):
    """Keep expensive demand changes visible even at high attainment."""
    stalls = stalls or {}
    return sorted((k for k in windows if windows[k].sensitivity > 0),
                  key=lambda k: -windows[k].sensitivity / (1 + stalls.get(k, 0)))


def interleave(windows, occurrences=None, stalls=None):
    """Alternate low attainment, large gaps, demand changes and recurring work."""
    occurrences = occurrences or {}
    stalls = stalls or {}

    def discount(k):
        return 1 + stalls.get(k, 0)

    def gap(k):
        return windows[k].gap / discount(k)

    def unused(k):
        return (1 - windows[k].attainment) / discount(k)

    low = sorted(windows, key=lambda k: (-unused(k), -gap(k)))
    large = sorted(windows, key=lambda k: (-gap(k), -unused(k)))
    ceiling = ceiling_order(windows, stalls)
    recurring = sorted((k for k in windows if occurrences.get(k, 0) > 0),
                       key=lambda k: -occurrences[k] * gap(k))
    order = {}
    for i, pair in enumerate(zip(low, large)):
        order.update(dict.fromkeys(pair))
        if i < len(ceiling):
            order[ceiling[i]] = None
        if i < len(recurring):
            order[recurring[i]] = None
    return list(order)


def ranked_programs(metrics, *, missing=(), stalls=None):
    """Repairs first. Use peak shares only as a fallback for unprofiled cases."""
    cycles = metrics.get("cycles_by_program") or {}
    shares = metrics.get("peak_percent_by_program") or {}
    speedups = metrics.get("speedup_by_program") or {}
    windows = {n: w for n in sorted(cycles) if (w := measured_window(metrics, n))}
    order = interleave(windows, metrics.get("application_occurrences_by_program"), stalls)
    priority = {name: i for i, name in enumerate(order)}

    def key(name):
        speedup = speedups.get(name)
        regression = genuine_cycles(speedup) and speedup < 1
        share = shares.get(name)
        if type(share) not in (float, int) or not isfinite(share) or not 0 <= share <= 100:
            share = float("inf")
        elapsed = cycles.get(name)
        return (name not in missing, not regression, speedup if regression else 1,
                priority.get(name, len(priority)), share, -elapsed if genuine_cycles(elapsed) else 0, name)

    return sorted(cycles.keys() | speedups.keys() | set(missing), key=key)


def recent_stalls(current, earlier):
    """Discount distinct, unsuccessful trials in the last three graded comparisons.

    A repeated binary consumes a history slot but is never another failed trial.
    This lets a case regain priority while work proceeds elsewhere.
    """
    from itertools import islice

    protocol = current.metrics.get("invocation_protocol")
    if not protocol or not all(current.basis):
        return {}
    history = []
    for m in (current, *islice(earlier, 3)):
        if m.basis != current.basis or m.metrics.get("invocation_protocol") != protocol:
            break
        history.append(m)
    counts = {}
    for name in current.timed:
        attempts = {}
        scope = None
        for m in history:
            if not measured_window(m.metrics, name):
                break
            profile = m.metrics["profile_by_program"][name]
            row = profile["activity"]
            digest = row.get("elf_sha256")
            scope = scope or row.get("scope_sha256")
            if not digest or not scope or row.get("scope_sha256") != scope:
                break
            attempts.setdefault(digest, m.metrics["cycles_by_program"][name])
        best = float("inf")
        streak = 0
        for cycles in reversed(attempts.values()):
            if cycles < best:
                best, streak = cycles, 0
            else:
                streak += 1
        if streak:
            counts[name] = streak
    return counts
