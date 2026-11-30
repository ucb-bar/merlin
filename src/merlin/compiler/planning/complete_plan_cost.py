"""Exact complete application costs and declared serial link sensitivity.

The range contract is affine in inverse service rate. It applies only to
serialized traffic excluded from the fixed estimate; it cannot interpolate a
backpressured device timing model or prove a range from three samples. A
provider-certified complete piecewise table supports exhaustive cell comparison
without interpolating the base timing between observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


def _rational(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


@dataclass(frozen=True)
class CompletePlanCost:
    """Provider estimate for the complete synchronous application, on one target.

    Device cycles include compute, transfers at the selected target's link and
    DRAM timing, instruction loading, and every launch. Host cycles include all
    host work and synchronization. Missing terms must return None instead of
    constructing this record. These are estimates, not execution qualification.
    """

    device_cycles: int
    host_cycles: int
    device_clock_hz: int
    host_clock_hz: int
    target_identity: str
    model_identity: str
    provenance: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("device_cycles", "host_cycles", "device_clock_hz", "host_clock_hz"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name.endswith("_hz") else 0):
                raise ValueError(f"complete plan {name} must be an explicit nonnegative count or positive clock")
        for name in ("target_identity", "model_identity"):
            if type(getattr(self, name)) is not str or not getattr(self, name).strip():
                raise ValueError(f"complete plan requires {name}")
        if (type(self.provenance) is not tuple or not self.provenance
                or any(type(item) is not str or not item.strip() for item in self.provenance)):
            raise ValueError("complete plan provenance must be immutable nonempty strings")

    @property
    def seconds(self):
        return Fraction(self.device_cycles, self.device_clock_hz) + Fraction(self.host_cycles, self.host_clock_hz)

    def to_dict(self):
        return {
            "device_cycles": self.device_cycles,
            "host_cycles": self.host_cycles,
            "device_clock_hz": self.device_clock_hz,
            "host_clock_hz": self.host_clock_hz,
            "target_identity": self.target_identity,
            "model_identity": self.model_identity,
            "provenance": list(self.provenance),
            "estimated_seconds": {"numerator": self.seconds.numerator, "denominator": self.seconds.denominator},
        }


@dataclass(frozen=True)
class CompletePlanCostRange:
    """An explicit additive serial-link model, not measured protocol throughput.

    ``base`` includes all non-link complete-plan terms, including DMA already
    timed by a device model. ``link_bytes`` counts only additional serialized
    traffic, never those DMA bytes again. Device timing in ``base`` must be
    independent of this declared link service interval. The provider attests
    that decomposition through ``provenance``. Missing terms return None.
    """

    base: CompletePlanCost
    link_bytes: int
    service_bytes_per_second: tuple[int, int, int]
    service_identity: str
    provenance: tuple[str, ...]

    def __post_init__(self):
        if type(self.base) is not CompletePlanCost:
            raise ValueError("ranged complete plan requires a complete fixed cost")
        if type(self.link_bytes) is not int or self.link_bytes < 0:
            raise ValueError("ranged complete plan link bytes must be a nonnegative integer")
        rates = self.service_bytes_per_second
        if (type(rates) is not tuple or len(rates) != 3
                or any(type(rate) is not int or rate <= 0 for rate in rates)
                or not rates[0] <= rates[1] <= rates[2]):
            raise ValueError("link service requires positive ordered lower, nominal, upper integer rates")
        if type(self.service_identity) is not str or not self.service_identity.strip():
            raise ValueError("ranged complete plan requires service identity")
        if (type(self.provenance) is not tuple or not self.provenance
                or any(type(item) is not str or not item.strip() for item in self.provenance)):
            raise ValueError("ranged complete plan requires immutable decomposition provenance")

    def seconds_at(self, service_bytes_per_second):
        if type(service_bytes_per_second) is not int or service_bytes_per_second <= 0:
            raise ValueError("link service must be a positive integer rate")
        return self.base.seconds + Fraction(self.link_bytes, service_bytes_per_second)

    @property
    def seconds(self):
        return self.seconds_at(self.service_bytes_per_second[1])

    def to_dict(self):
        return {
            "base": self.base.to_dict(), "link_bytes": self.link_bytes,
            "service_bytes_per_second": dict(zip(("lower", "nominal", "upper"), self.service_bytes_per_second)),
            "service_identity": self.service_identity, "provenance": list(self.provenance),
            "contract": "base_seconds + serialized_link_bytes / service_bytes_per_second",
            "scope": "declared additive serial traffic; excludes DMA already included in device timing",
            "estimated_seconds": _rational(self.seconds),
        }


def _cost_identity(cost):
    base = cost.base if type(cost) is CompletePlanCostRange else cost
    identity = (base.target_identity, base.model_identity, base.device_clock_hz, base.host_clock_hz)
    if type(cost) is CompletePlanCostRange:
        return (*identity, cost.service_identity, cost.service_bytes_per_second)
    return identity


def _validate_tolerance(relative_tolerance):
    if type(relative_tolerance) not in (int, Fraction) or relative_tolerance < 0:
        raise ValueError("relative tolerance must be an explicit nonnegative exact rational")
    return Fraction(relative_tolerance)


def compare_complete_plan_costs(estimates, *, relative_tolerance=Fraction(0)):
    """Compare immutable (stable identity, cost or None) rows exactly.

    A dominant candidate is cheapest everywhere. Otherwise prefer a candidate
    within the declared relative tolerance of every competitor everywhere;
    choose nominal cost, then stable identity within each qualifying set. If
    neither exists, choose nominally and report endpoint regret. For affine
    functions of 1/r, both dominance and multiplicative-tolerance inequalities
    are affine, so checking both endpoints proves the entire closed interval.
    Unknown estimates prohibit a performance choice; inconsistent facts refuse.
    """
    relative_tolerance = _validate_tolerance(relative_tolerance)
    if type(estimates) is not tuple or not estimates or len(estimates) > 100_000:
        raise ValueError("complete plan comparison requires a bounded nonempty immutable roster")
    known, unknown, identities, common = [], [], set(), None
    for row in estimates:
        if type(row) is not tuple or len(row) != 2 or type(row[0]) is not str or not row[0].strip():
            raise ValueError("complete plan estimates require stable nonempty string identities")
        identity, cost = row
        if identity in identities:
            raise ValueError("complete plan identities must be distinct")
        identities.add(identity)
        if cost is None:
            unknown.append(identity)
            continue
        if type(cost) not in (CompletePlanCost, CompletePlanCostRange):
            raise ValueError("application estimator must return CompletePlanCost, CompletePlanCostRange or None")
        fact_identity = _cost_identity(cost)
        if common is not None and fact_identity != common:
            raise ValueError("complete plan costs refer to different targets, clocks, timing models, or link service declarations")
        common = fact_identity
        known.append((identity, cost))
    if unknown:
        return {"schema": "merlin.complete_plan_comparison.v1", "qualification": "estimate_only",
                "status": "unknown", "selected_identity": None, "unknown": sorted(unknown),
                "relative_tolerance": _rational(relative_tolerance)}
    known.sort(key=lambda row: (row[1].seconds, row[0]))
    ranged = type(known[0][1]) is CompletePlanCostRange
    rates = known[0][1].service_bytes_per_second if ranged else (None, None, None)
    costs = {identity: tuple(cost.seconds_at(rate) for rate in rates) if ranged else (cost.seconds,) * 3
             for identity, cost in known}
    endpoint_best = {i: min(values[i] for values in costs.values()) for i in (0, 2)}

    def acceptable(identity, factor):
        return all(costs[identity][i] <= factor * endpoint_best[i] for i in (0, 2))

    dominant = [identity for identity, _ in known if acceptable(identity, 1)]
    tolerated = [identity for identity, _ in known if acceptable(identity, 1 + relative_tolerance)]
    selected = (dominant or tolerated or [known[0][0]])[0]
    status = "dominant" if dominant else "within_tolerance" if tolerated else "nominal_only"
    scenarios = {}
    for index, name in enumerate(("lower", "nominal", "upper")):
        best = min(values[index] for values in costs.values())
        scenarios[name] = {
            "service_bytes_per_second": rates[index],
            "best_seconds": _rational(best),
            "plans": {identity: {
                "seconds": _rational(values[index]),
                "regret_seconds": _rational(values[index] - best),
                "relative_regret": _rational((values[index] - best) / best) if best else
                                   _rational(Fraction(0)) if not values[index] else None,
            } for identity, values in sorted(costs.items())},
        }
    return {
        "schema": "merlin.complete_plan_comparison.v1", "status": status, "selected_identity": selected,
        "relative_tolerance": _rational(relative_tolerance), "scenarios": scenarios,
        "estimates": {identity: cost.to_dict() for identity, cost in sorted(known)},
        "proof": "pairwise cost and relative-tolerance differences are affine in inverse service; endpoints bound the closed interval"
                 if ranged else "exact fixed complete-plan costs",
        "qualification": "estimate_only",
    }


def _exact_service(value):
    if type(value) not in (int, Fraction) or value <= 0:
        raise ValueError("service rates must be explicit positive exact rationals")
    return Fraction(value)


@dataclass(frozen=True)
class CompletePlanCostCell:
    """A provider-declared fixed complete base on one exact service cell.

    Both open-endpoint limits must be compared: the fixed base can jump at a
    boundary. A singleton is legal only when both its endpoints are closed.
    """

    lower_service: Fraction
    upper_service: Fraction
    lower_closed: bool
    upper_closed: bool
    base: CompletePlanCost

    def __post_init__(self):
        lower, upper = _exact_service(self.lower_service), _exact_service(self.upper_service)
        if (type(self.lower_closed) is not bool or type(self.upper_closed) is not bool
                or lower > upper or lower == upper and not (self.lower_closed and self.upper_closed)):
            raise ValueError("service cell requires ordered bounds and a nonempty open/closed interval")
        if type(self.base) is not CompletePlanCost:
            raise ValueError("every service cell requires a known complete base cost")
        object.__setattr__(self, "lower_service", lower)
        object.__setattr__(self, "upper_service", upper)

    @property
    def interval(self):
        return self.lower_service, self.upper_service, self.lower_closed, self.upper_closed

    def contains(self, rate):
        return ((self.lower_service < rate or self.lower_closed and self.lower_service == rate)
                and (rate < self.upper_service or self.upper_closed and rate == self.upper_service))

    def to_dict(self):
        return dict(lower_service=_rational(self.lower_service), upper_service=_rational(self.upper_service),
                    lower_closed=self.lower_closed, upper_closed=self.upper_closed, base=self.base.to_dict())


@dataclass(frozen=True)
class PiecewiseCompletePlanCost:
    """A complete, provider-certified table with exact service-cell coverage.

    Inside every cell, elapsed time is cell.base.seconds + link_bytes / rate.
    The provider must establish constancy of the base throughout each cell;
    point measurements alone cannot establish that claim. Additional link bytes
    exclude traffic already timed in the cell base. No missing cell is allowed.
    """

    cells: tuple[CompletePlanCostCell, ...]
    link_bytes: int
    service_bytes_per_second: tuple[Fraction, Fraction, Fraction]
    service_identity: str
    provenance: tuple[str, ...]

    def __post_init__(self):
        if (type(self.cells) is not tuple or not self.cells or len(self.cells) > 100_000
                or any(type(cell) is not CompletePlanCostCell for cell in self.cells)):
            raise ValueError("piecewise cost requires an immutable complete bounded service-cell table")
        if type(self.link_bytes) is not int or self.link_bytes < 0:
            raise ValueError("piecewise link bytes must be an explicit nonnegative integer")
        rates = self.service_bytes_per_second
        if type(rates) is not tuple or len(rates) != 3:
            raise ValueError("piecewise service requires lower, nominal, upper rates")
        rates = tuple(_exact_service(rate) for rate in rates)
        if not rates[0] <= rates[1] <= rates[2]:
            raise ValueError("piecewise service rates must be ordered")
        first, last = self.cells[0], self.cells[-1]
        if (first.lower_service != rates[0] or last.upper_service != rates[2]
                or not first.lower_closed or not last.upper_closed):
            raise ValueError("service cells must cover the entire declared closed service interval")
        common = _cost_identity(first.base)
        for index, cell in enumerate(self.cells):
            if _cost_identity(cell.base) != common:
                raise ValueError("service cell costs refer to different targets, clocks, or timing models")
            if index:
                previous = self.cells[index - 1]
                if (previous.upper_service != cell.lower_service
                        or previous.upper_closed == cell.lower_closed):
                    raise ValueError("service cells must partition the interval without gaps or overlaps")
        if type(self.service_identity) is not str or not self.service_identity.strip():
            raise ValueError("piecewise cost requires service identity")
        if (type(self.provenance) is not tuple or not self.provenance
                or any(type(item) is not str or not item.strip() for item in self.provenance)):
            raise ValueError("piecewise cost requires immutable cell-constancy provenance")
        object.__setattr__(self, "service_bytes_per_second", rates)

    def seconds_at(self, service_bytes_per_second):
        rate = _exact_service(service_bytes_per_second)
        for cell in self.cells:
            if cell.contains(rate):
                return cell.base.seconds + self.link_bytes / rate
        raise ValueError("service rate is outside the declared cell partition")

    @property
    def seconds(self):
        return self.seconds_at(self.service_bytes_per_second[1])

    @property
    def comparison_identity(self):
        return (_cost_identity(self.cells[0].base), self.service_identity, self.service_bytes_per_second,
                tuple(cell.interval for cell in self.cells))

    def to_dict(self):
        return dict(cells=[cell.to_dict() for cell in self.cells], link_bytes=self.link_bytes,
                    service_bytes_per_second={name: _rational(rate) for name, rate in
                                              zip(("lower", "nominal", "upper"), self.service_bytes_per_second)},
                    service_identity=self.service_identity, provenance=list(self.provenance),
                    contract="provider-certified constant cell base + additional serialized_link_bytes / service_rate",
                    estimated_seconds=_rational(self.seconds))


def _service_regret(rate, costs):
    best = min(costs.values())
    return {
        "service_bytes_per_second": _rational(rate), "best_seconds": _rational(best),
        "plans": {identity: {
            "seconds": _rational(value), "regret_seconds": _rational(value - best),
            "relative_regret": _rational((value - best) / best) if best else
                               _rational(Fraction(0)) if not value else None,
        } for identity, value in sorted(costs.items())},
    }


def compare_piecewise_complete_plan_costs(estimates, *, relative_tolerance=Fraction(0)):
    """Prove dominance/tolerance over every cell, or retain a nominal choice.

    All candidates must provide the same exact partition and comparable base
    facts. Each cell's two one-sided endpoint limits suffice because pairwise
    cost and relative-tolerance differences are affine in inverse service there.
    Closed singleton cells are checked independently. This is exhaustive cell
    comparison under the provider's constancy contract, never sample inference.
    """
    tolerance = _validate_tolerance(relative_tolerance)
    if type(estimates) is not tuple or not estimates or len(estimates) > 100_000:
        raise ValueError("piecewise comparison requires a bounded nonempty immutable roster")
    known, unknown, identities, common = [], [], set(), None
    for row in estimates:
        if type(row) is not tuple or len(row) != 2 or type(row[0]) is not str or not row[0].strip():
            raise ValueError("piecewise estimates require stable nonempty string identities")
        identity, cost = row
        if identity in identities:
            raise ValueError("piecewise plan identities must be distinct")
        identities.add(identity)
        if cost is None:
            unknown.append(identity)
            continue
        if type(cost) is not PiecewiseCompletePlanCost:
            raise ValueError("piecewise estimator must return PiecewiseCompletePlanCost or None")
        if common is not None and cost.comparison_identity != common:
            raise ValueError("piecewise costs require identical targets, clocks, models, service, and cell partition")
        common = cost.comparison_identity
        known.append((identity, cost))
    result = dict(schema="merlin.piecewise_complete_plan_comparison.v1", qualification="estimate_only",
                  relative_tolerance=_rational(tolerance))
    if unknown:
        return dict(result, status="unknown", selected_identity=None, unknown=sorted(unknown))
    known.sort(key=lambda row: (row[1].seconds, row[0]))
    dominant = {identity for identity, _ in known}
    tolerated = set(dominant)
    cell_reports = []
    for index, reference in enumerate(known[0][1].cells):
        limits = {}
        for name, rate in (("lower", reference.lower_service), ("upper", reference.upper_service)):
            costs = {identity: cost.cells[index].base.seconds + cost.link_bytes / rate for identity, cost in known}
            best = min(costs.values())
            dominant.intersection_update(identity for identity, value in costs.items() if value <= best)
            tolerated.intersection_update(identity for identity, value in costs.items() if value <= (1 + tolerance) * best)
            limits[name] = _service_regret(rate, costs)
        cell_reports.append(dict(index=index, lower_closed=reference.lower_closed,
                                 upper_closed=reference.upper_closed, endpoint_limits=limits))
    eligible = dominant or tolerated
    selected = next((identity for identity, _ in known if identity in eligible), known[0][0])
    scenarios = {name: _service_regret(rate, {identity: cost.seconds_at(rate) for identity, cost in known})
                 for name, rate in zip(("lower", "nominal", "upper"), known[0][1].service_bytes_per_second)}
    return dict(result, status="dominant" if dominant else "within_tolerance" if tolerated else "nominal_only",
                selected_identity=selected, scenarios=scenarios, cells=cell_reports,
                estimates={identity: cost.to_dict() for identity, cost in sorted(known)},
                proof="complete closed-interval partition; pairwise cost and tolerance differences affine in inverse service within each certified cell; all one-sided endpoint limits and singleton cells checked")
