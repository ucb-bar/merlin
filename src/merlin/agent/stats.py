"""Small statistics for study reports: binomial intervals and quartiles, no dependencies.

A study runs few repeats per arm, so its report gives intervals and spreads
instead of bare means, and never a p-value: with 3-10 runs per arm the honest
summary is "these intervals overlap" or "they do not".
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """The Wilson score interval for k successes in n trials (95% by default); None when n is 0.

    Unlike k/n ± z·se it stays inside [0, 1] and is not degenerate at 0/n or n/n.
    """
    if n <= 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def quartiles(values: Iterable[float | None]) -> dict[str, float] | None:
    """``{"n", "median", "q1", "q3"}`` of the known values (linear interpolation); None when there are none."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    q1, median, q3 = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) > 1 else (xs[0],) * 3
    return {"n": len(xs), "median": median, "q1": q1, "q3": q3}


__all__ = ["quartiles", "wilson"]
