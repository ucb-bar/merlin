"""Freeze conservative schedule preferences from paired, confirmed compilation trials."""

from math import isfinite

from merlin.common.digest import canonical_sha256, is_sha256
from merlin.common.text import identifier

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
    for field in ("elf_sha256", "program_schedule_lowering_sha256"):
        if {s[field] for s in incumbent} & {s[field] for s in candidate}:
            return []  # repeated measurements of one implementation cannot qualify a rewrite
    return [trial["cycles"] / base["cycles"] for base, trial in zip(incumbent, candidate, strict=True)]


# Only physical extents can interpolate. Layout, tails and storage remain exact.
_EXTENTS = {"m", "n", "k", "height", "width", "batch", "channels", "filters"}
_VECTORS = {"kernel": 2, "stride": 2, "dilation": 2, "padding": 4, "tails": 4,
            "tile": 3, "tile_counts": 3, "element_bytes": 3, "fixed_k_n": 2}


def _label(value):
    return (isinstance(value, str) and identifier(value, extra="._-")
            and not any(is_sha256(part, allow_upper=True) for part in value.split(".")))


def _vector(values, length, minimum=1):
    return (isinstance(values, (list, tuple)) and len(values) == length
            and all(type(n) is int and n >= minimum for n in values))


def _window(values):
    return (isinstance(values, (list, tuple)) and len(values) == 10
            and _label(values[0]) and type(values[1]) is bool and type(values[9]) is bool
            and all(_vector(pair, 2) for pair in values[2:5])
            and _vector(values[5], 4, 0) and _vector(values[6:9], 3))


def _resources(value):
    # These are exact profile descriptors. The emitter checks physical legality.
    limits = {"operand_bytes", "accumulator_bytes", "max_m_blocks", "max_n_blocks",
              "max_k_blocks", "candidate_budget"}
    flags = {"partial_output_tiles", "partial_output_blocks"}
    return (isinstance(value, dict) and {"operand_bytes", "accumulator_bytes"} <= value.keys() <= limits | flags
            and all(type(n) is bool if key in flags else type(n) is int and n > 0 for key, n in value.items()))


def _storage(value):
    if not isinstance(value, dict) or value.keys() != {"lhs", "rhs", "accumulator"}:
        return False
    names = set()
    for role, view in value.items():
        if role == "accumulator" and view is None:
            continue
        if (not isinstance(view, dict)
                or view.keys() != {"name", "backing", "unit_bytes", "capacity", "alignment", "base"}
                or not _label(view["name"]) or not _label(view["backing"]) or view["name"] in names
                or not _vector([view["unit_bytes"], view["capacity"], view["alignment"]], 3)
                or type(view["base"]) is not int or view["base"] < 0 or view["base"] % view["alignment"]):
            return False
        names.add(view["name"])
    return True


def _domain(profile):
    """Reject replay selectors even when numeric or nested inside an exact feature."""
    if not isinstance(profile, dict) or not _EXTENTS.intersection(profile):
        raise ValueError("a schedule profile needs a physical shape extent")
    domain = {}
    for name, value in profile.items():
        if name in _EXTENTS or name == "row_bytes":
            if type(value) is int and value > 0:
                continue
            valid = False
        elif name in _VECTORS:
            valid = _vector(value, _VECTORS[name], 0 if name in ("tails", "padding") else 1)
        elif name in ("schema", "mapping"):
            valid = _label(value)
        elif name == "contract":
            valid = _window(value)
        elif name == "tail_pattern":
            valid = isinstance(value, (tuple, list)) and len(value) == 3 and all(type(v) is bool for v in value)
        elif name == "resources":
            valid = _resources(value)
        elif name == "storage":
            valid = _storage(value)
        else:
            valid = False
        if not valid:
            raise ValueError(f"invalid or unsupported schedule profile feature {name!r}")
        domain[name] = value
    return domain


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
        if not any(len({a[key] for a in axes}) > 1 for key in axes[0].keys() & _EXTENTS):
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
