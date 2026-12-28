"""Bounded exact covers of dispatch candidates. Costs compare a single substitution in a common baseline."""

from collections import defaultdict

from merlin.common.digest import canonical_sha256 as digest

from .policy import FEATURES, choose


def _components(sites, rows):
    position = {name: i for i, name in enumerate(sites)}
    end = list(range(len(sites)))
    owner = {}
    anchored = defaultdict(list)
    for row in rows:
        roots = sorted(position[name] for name in row["sites"])
        first, last = roots[0], roots[-1]
        end[first] = max(end[first], last)
        anchored[first].append(row)
        for op in row["ops"]:
            other = owner.setdefault(op, first)
            a, b = sorted((first, other))
            end[a] = max(end[a], b)
    first = 0
    while first < len(sites):
        last = end[first]
        i = first
        while i <= last:
            last = max(last, end[i])
            i += 1
        yield sites[first : last + 1], [r for j in range(first, last + 1) for r in anchored[j]]
        first = last + 1


def _class(members, rows):
    pos = {name: i for i, name in enumerate(members)}
    op_ids = {x: i for i, x in enumerate(sorted({x for r in rows for x in r["ops"]}))}
    values, tokens, signatures = {}, {}, []

    def key(row):
        return ([pos[s] for s in row["sites"]], row["family"], [op_ids[i] for i in row["ops"]])

    for row in sorted(rows, key=key):
        wires = [[values.setdefault(v, len(values)) for v in row[role]] for role in ("inputs", "outputs")]
        signature = [key(row), wires]
        tokens[row["id"]] = digest(signature)
        signatures.append(signature)
    return digest(["merlin.dispatch_component.v1", signatures]), tokens


def _options(members, rows, initial, tokens, limit):
    def option(ids):
        return digest(sorted(tokens[i] for i in ids))

    options = {option(initial): initial}
    by_site = defaultdict(list)
    for row in rows:
        for name in row["sites"]:
            by_site[name].append(row)
    baseline_rows = [r for r in rows if r["id"] in initial]

    def rank(row):
        parameters = row.get("signature", {}).get("parameters", {})
        return -len(row["sites"]), -len(row["ops"]), "row_batches" not in parameters

    ranked = sorted(rows, key=rank)
    # Sample whole policies before enumerating subranges of a single large batch.
    # Each policy must preserve the incumbent's device work and observable exits.
    modes = dict.fromkeys(
        mode for row in ranked for mode in FEATURES
        if mode in row.get("signature", {}).get("parameters", {})
    )
    for mode in modes:
        if len(options) >= limit:
            break
        ids = choose(rows, initial, {"prefer": [mode]})
        options.setdefault(option(ids), ids)

    # Compare complete splits before substituting an arbitrary single window.
    # Halving the admissible width bounds the number of samples logarithmically.
    widths = {mode: max(len(r["sites"]) for r in rows
                        if mode in r["signature"].get("parameters", {})) for mode in modes}
    while widths and len(options) < limit:
        widths = {mode: (width + 1) // 2 for mode, width in widths.items() if width > 2}
        for mode, width in widths.items():
            if len(options) >= limit:
                break
            ids = choose(rows, initial, {"prefer": [mode], "max_products": width})
            options.setdefault(option(ids), ids)

    for row in ranked:
        if len(options) >= limit:
            break
        # Give a joint dispatch a chance before host/device combinations exhaust the budget.
        replaced = [r for r in baseline_rows if not set(row["sites"]).isdisjoint(r["sites"])]
        if {s for r in replaced for s in r["sites"]} != set(row["sites"]):
            continue
        kept = [r for r in baseline_rows if r not in replaced]
        if any(not set(row["ops"]).isdisjoint(r["ops"]) for r in kept):
            continue
        ids = [r["id"] for r in kept] + [row["id"]]
        options.setdefault(option(ids), ids)
    stack = [(frozenset(), frozenset(), ())]
    budget = max(32, 4 * limit * (len(members) + len(rows)))
    while stack and budget:
        covered, busy, ids = stack.pop()
        budget -= 1
        if len(covered) == len(members):
            token = option(ids)
            if token not in options and len(options) == limit:
                return options, False
            options.setdefault(token, list(ids))
            continue
        name = next(s for s in members if s not in covered)
        for row in reversed(by_site[name]):
            if covered.isdisjoint(row["sites"]) and busy.isdisjoint(row["ops"]):
                stack.append((covered.union(row["sites"]), busy.union(row["ops"]), (*ids, row["id"])))
    return options, not stack


def _interval_count(members, rows):
    """Count every split without listing it when sites determine all conflicts."""
    starts = defaultdict(list)
    position = {site: i for i, site in enumerate(members)}
    occupied = {}
    for row in rows:
        sites = sorted(position[s] for s in row["sites"])
        first, end = sites[0], sites[-1] + 1
        if end - first != len(sites):
            return None
        for op in row["ops"]:
            # All regions using this op must share a site. Otherwise two
            # adjacent intervals may interfere and a scalar count is unsafe.
            left, right = occupied.get(op, (first, end))
            left, right = max(first, left), min(end, right)
            if left >= right:
                return None
            occupied[op] = left, right
        starts[first].append(end)
    counts = [0] * len(members) + [1]
    for start in reversed(range(len(members))):
        counts[start] = sum(counts[end] for end in starts[start])
    return counts[0]


def comparisons(sites, rows, baseline, limit):
    """Enumerate component alternatives around a valid baseline, including bounded-search status."""
    initial_ids = set(baseline)
    reports = []
    for members, candidates in _components(sites, rows):
        kind, tokens = _class(members, candidates)
        initial = [r["id"] for r in candidates if r["id"] in initial_ids]
        options, complete = _options(members, candidates, initial, tokens, limit)
        total = len(options) if complete else None
        if not complete and len(set(tokens.values())) == len(tokens):
            total = _interval_count(members, candidates)
        reports.append(
            {
                "class": kind,
                "sites": members,
                "baseline": next(iter(options)),
                "options": options,
                "total_covers": total,
                "complete_for_candidates": complete,
            }
        )
    return reports
