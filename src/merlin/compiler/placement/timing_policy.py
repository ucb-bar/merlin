"""Freeze conservative schedule preferences from paired, confirmed compilation trials."""

from math import isfinite

from merlin.common.digest import canonical_sha256, is_sha256

SCHEMA = "merlin.schedule_timing_policy.v1"


def _paired_ratios(row):
    arms = row.get("samples", {})
    incumbent, candidate = arms.get("baseline", ()), arms.get("candidate", ())
    if len(incumbent) != len(candidate) or len(incumbent) < 2:
        return []
    for sample in (*incumbent, *candidate):
        cycles = sample.get("cycles")
        if (type(cycles) is not int or cycles <= 0 or not sample.get("commands")
                or not all(is_sha256(sample.get(key)) for key in
                           ("elf_sha256", "timing_sha256", "program_schedule_lowering_sha256"))):
            return []
    return [trial["cycles"] / base["cycles"] for base, trial in zip(incumbent, candidate, strict=True)]


def _domain(profile):
    """Keep categorical features exact and interpolate only numeric coordinates."""
    return {key: value for key, value in profile.items() if type(value) is not int}


def _coordinates(profile):
    return {key: value for key, value in profile.items() if type(value) is int}


def freeze(identity, training, *, margin=0.01):
    """Keep a class only where separate training captures agree on the faster legal schedule."""
    if not isfinite(margin) or not 0 <= margin < 1:
        raise ValueError("timing policy margin must lie in [0, 1)")
    if not training:
        raise ValueError("timing policy requires paired training results")
    classes, seen = {}, set()
    runner = training[0].get("runner")
    if not runner or not is_sha256(runner):
        raise ValueError("timing policy requires a pinned runner identity")
    for receipt in training:
        if receipt["identity"] != identity or receipt.get("split") != "train" or receipt.get("runner") != runner:
            raise ValueError("timing policy requires training from the same target and strategy")
        capture = receipt["capture"]
        if not is_sha256(capture) or capture in seen:
            raise ValueError("training captures must be independently identified")
        seen.add(capture)
        profile = receipt["profile"]
        key = canonical_sha256(_domain(profile))
        winner, baseline = receipt["selected"], receipt["baseline"]
        evidence = receipt["trials"]
        confirmations = [row for row in evidence.get("confirmations", ())
                         if row["proposed"] == [winner] and row["incumbent"] == [baseline]]
        ranked = [row for row in evidence.get("comparisons", ())
                  if row["option"] == winner and row["baseline"] == baseline]
        ratios = [_paired_ratios(row) for row in (*ranked, *confirmations)]
        qualified = (winner != baseline and evidence.get("status") == "confirmed_on_runner" and ranked
                     and confirmations and all(group and max(group) < 1 - margin for group in ratios))
        classes.setdefault(key, []).append((profile, winner if qualified else None, receipt))

    rules = {}
    for key, rows in classes.items():
        winners = {winner for _, winner, _ in rows}
        axes = [_coordinates(profile) for profile, _, _ in rows]
        if len(rows) < 2 or len(winners) != 1 or None in winners or any(a.keys() != axes[0].keys() for a in axes):
            continue
        if len({canonical_sha256(axis) for axis in axes}) < 2:
            continue  # repeated inputs on one geometry cannot qualify a shape preference
        selected, = winners
        if len({row["baseline"] for _, _, row in rows}) != 1:
            continue
        # Keep the supported feature envelope and exact evidence identities.
        rules[key] = {
            "baseline": rows[0][2]["baseline"],
            "selected": selected,
            "bounds": {name: [min(a[name] for a in axes), max(a[name] for a in axes)] for name in axes[0]},
            "training": [
                {"capture": row["capture"], "receipt_sha256": canonical_sha256(row),
                 "comparisons": [trial["median_ratio"]
                                 for trial in row["trials"]["comparisons"]
                                 if trial["option"] == selected and "median_ratio" in trial]}
                for _, _, row in rows
            ],
        }
    return {"schema": SCHEMA, "identity": identity, "margin": margin, "runner": runner, "rules": rules}


def choose(policy, identity, profile, *, baseline, legal):
    """A preference may influence selection only on a current legal, in-domain candidate."""
    if policy.get("schema") != SCHEMA or policy.get("identity") != identity:
        raise ValueError("timing policy identity does not match the active compiler and target")
    rule = policy["rules"].get(canonical_sha256(_domain(profile)))
    if rule is None or rule["baseline"] != baseline or rule["selected"] not in legal:
        return baseline
    values, bounds = _coordinates(profile), rule["bounds"]
    if values.keys() != bounds.keys() or any(not low <= values[key] <= high for key, (low, high) in bounds.items()):
        return baseline
    return rule["selected"]
