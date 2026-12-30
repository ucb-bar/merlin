"""Bounded search with target-supplied cycle intervals for regions and their interactions."""

import heapq
from itertools import count
from math import inf

from merlin.common.digest import is_sha256


def bounded_plan(components, model):
    """Minimize the upper bound of a serial cost decomposition over legal component choices.

    A term can depend on several components (packing, residency, spill or synchronization).
    An absent entry is unknown: its interval is [0, infinity]. The caller supplies the
    target-specific nonoverlapping decomposition, including any placement-independent work.
    """
    if (
        model.get("schema") != "merlin.dispatch_serial_costs.v1"
        or not is_sha256(model.get("evidence_sha256"))
        or not isinstance(model.get("terms"), list)
        or not model["terms"]
    ):
        raise ValueError("expected evidence-pinned serial dispatch cost terms")
    budget = model.get("max_states", 4096)
    if type(budget) is not int or budget < 1:
        raise ValueError("dispatch cost model requires a positive state budget")
    menus = [c["options"] for c in components]
    terms = []
    for term in model["terms"]:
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
