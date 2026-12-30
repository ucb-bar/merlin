"""Sensitivity to the training split on small, fully measured panels."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import comb, isclose
from statistics import fmean

from merlin.contracts.views import Record
from merlin.tools.cca.calibration import qualify
from merlin.tools.cca.outcomes import DEFAULT_PARITY_BPS


def balanced_splits(rows: list[Record], *, band_bps: int = DEFAULT_PARITY_BPS) -> Record:
    """Count every partition. Never select a model by its validation score."""
    n = len(rows)
    if n < 10 or comb(n, n // 2) > 4096:
        raise ValueError("expected a small panel with at least 10 cases and at most 4096 splits")
    trials: Counter[int] = Counter()
    qualified = outside = beat_neutral = beat_median = ties = 0
    errors, baselines = [], []
    for indices in combinations(range(n), n // 2):
        train = [rows[i] for i in indices]
        holdout = [row for i, row in enumerate(rows) if i not in indices]
        model = qualify(train, holdout, band_bps=band_bps)
        qualified += model["qualified"]
        trials[model["trials"]] += 1
        outside += model["outside"]
        error, baseline = model["error"], model["median_error"]
        beat_neutral += error < model["neutral_error"]
        if isclose(error, baseline, abs_tol=1e-12, rel_tol=0):
            ties += 1
        else:
            beat_median += error < baseline
        errors.append(error)
        baselines.append(baseline)
    return {
        "scope": "overlapping_partitions", "training_cases": n // 2, "validation_cases": n - n // 2,
        "band_bps": band_bps, "splits": len(errors), "qualified": qualified, "trials": dict(sorted(trials.items())),
        "outside": outside, "queries": len(errors) * (n - n // 2), "beat_neutral": beat_neutral,
        "beat_median": beat_median, "tied_median": ties, "error": fmean(errors), "median_error": fmean(baselines),
    }
