"""Bounded search with target-supplied cycle intervals for regions and their interactions."""

import heapq
from itertools import count
from math import inf

from merlin.common.digest import is_sha256


def dominated_trials(component, qualified):
    """Strict dominance for one complete, independently qualified comparison.

    Bounds come from the trusted runner for this invocation. Cost models in
    a placement plan can propose an option but cannot suppress a trial.
    """
    if not isinstance(qualified, dict) or not component["complete_for_candidates"]:
        return {}
    bounds, best = qualified.get("bounds"), qualified.get("proposal")
    if (not isinstance(bounds, dict) or bounds.keys() != component["options"].keys()
            or not isinstance(best, str) or best not in bounds):
        return {}
    context = None
    for row in bounds.values():
        if (not isinstance(row, dict) or not isinstance(row.get("cycles"), list) or len(row["cycles"]) != 2
                or not is_sha256(row.get("trial_sha256")) or not is_sha256(row.get("context_sha256"))):
            return {}
        lo, hi = row["cycles"]
        if type(lo) is not int or type(hi) is not int or not 0 < lo <= hi:
            return {}
        if context is not None and context != row["context_sha256"]:
            return {}
        context = row["context_sha256"]
    # A varying denominator can invert the ordering of the paired ratios.
    base_lo, base_hi = bounds[component["baseline"]]["cycles"]
    upper = bounds[best]["cycles"][1]
    if base_lo != base_hi or upper >= base_lo:
        return {}
    return {opt: {"lower": row["cycles"][0], "winner": best, "upper": upper}
            for opt, row in bounds.items() if opt != component["baseline"] and row["cycles"][0] > upper}


def trials_match(report, bounds, baseline, winner):
    """Discard the shortcut on a refusal, changed trial, or failed confirmation."""
    if report["status"] != "confirmed_on_runner":
        return False
    for trial in [*report["comparisons"], report["confirmation"]]:
        for arm, option in (("baseline", baseline), ("candidate", trial.get("option", winner))):
            pin = bounds[option]
            lo, hi = pin["cycles"]
            samples = trial["samples"][arm]
            if len(samples) != report["repeats"] or any(
                s.get("context_sha256") != pin["context_sha256"] or s.get("trial_sha256") != pin["trial_sha256"]
                or not lo <= s["cycles"] <= hi for s in samples
            ):
                return False
    return True


def _region_terms(components, cycles):
    """One independent term per component. A missing region leaves the cover unknown."""
    for i, component in enumerate(components):
        entries = []
        for option, ids in component["options"].items():
            if all(key in cycles for key in ids):
                total = sum(cycles[key] for key in ids)
                entries.append({"options": [option], "cycles": [total, total]})
        yield {"components": [i], "entries": entries}


def bounded_plan(components, model):
    """Minimize the upper bound of a serial cost decomposition over legal component choices.

    A term can depend on several components (packing, residency, spill or synchronization).
    An absent entry is unknown: its interval is [0, infinity]. The caller supplies the
    target-specific nonoverlapping decomposition, including any placement-independent work.
    """
    cycles = model.get("region_cycles", {})
    if not isinstance(cycles, dict) or any(type(v) is not int or v < 0 for v in cycles.values()):
        raise ValueError("expected nonnegative serial region costs")
    supplied = model.get("terms", [])
    if (
        model.get("schema") != "merlin.dispatch_serial_costs.v1"
        or not is_sha256(model.get("evidence_sha256"))
        or not isinstance(supplied, list)
        or not (supplied or cycles)
    ):
        raise ValueError("expected evidence-pinned serial dispatch cost terms")
    budget = model.get("max_states", 4096)
    if type(budget) is not int or budget < 1:
        raise ValueError("dispatch cost model requires a positive state budget")
    menus = [c["options"] for c in components]
    terms = []
    if cycles:
        supplied = [*supplied, *_region_terms(components, cycles)]
    for term in supplied:
        scope = term["components"]
        if (
            not isinstance(scope, list)
            or any(type(i) is not int or not 0 <= i < len(menus) for i in scope)
            or len(set(scope)) != len(scope)
        ):
            raise ValueError("invalid cost term component indices")
        entries = {}
        for entry in term["entries"]:
            options = tuple(entry["options"])
            lo, hi = entry["cycles"]
            if (
                len(options) != len(scope)
                or any(v not in menus[i] for v, i in zip(options, scope, strict=True))
                or options in entries
                or type(lo) is not int
                or type(hi) is not int
                or not 0 <= lo <= hi
            ):
                raise ValueError("invalid or duplicate dispatch cost interval")
            entries[options] = lo, hi
        terms.append((scope, entries))

    def interval(partial):
        lower, upper = 0, 0
        for scope, entries in terms:
            unknown = [i for i in scope if i >= len(partial)]
            if not unknown:
                lo, hi = entries.get(tuple(partial[i] for i in scope), (0, inf))
            else:
                expected = 1
                for i in unknown:
                    expected *= len(menus[i])
                compatible = [
                    bounds
                    for options, bounds in entries.items()
                    if all(i >= len(partial) or partial[i] == option for i, option in zip(scope, options))
                ]
                lo = min((v[0] for v in compatible), default=0) if len(compatible) == expected else 0
                hi = inf
            lower += lo
            upper += hi
        return lower, upper

    best = tuple(c["baseline"] for c in components)
    _, upper = interval(best)
    seq = count()
    queue = [(interval(())[0], next(seq), ())]
    visited, pruned = 0, 0
    completed_lower = inf
    while queue and visited < budget:
        lo, _, partial = heapq.heappop(queue)
        visited += 1
        if lo >= upper:
            pruned += 1 + len(queue)
            queue.clear()
            break
        if len(partial) == len(menus):
            completed_lower = min(completed_lower, lo)
            _, candidate_upper = interval(partial)
            if candidate_upper < upper:
                best, upper = partial, candidate_upper
            continue
        for option in menus[len(partial)]:
            child = (*partial, option)
            bound, _ = interval(child)
            if bound >= upper:
                pruned += 1
            else:
                heapq.heappush(queue, (bound, next(seq), child))
    lower = min(completed_lower, upper, queue[0][0] if queue else inf)
    return {
        "options": list(best),
        "states": visited,
        "pruned": pruned,
        "exhausted": not queue,
        "lower_cycles": lower if lower != inf else None,
        "upper_cycles": upper if upper != inf else None,
        "gap_cycles": upper - lower if upper != inf else None,
        "scope": "enumerated legal covers under the supplied serial cost model",
        "evidence_sha256": model["evidence_sha256"],
    }
