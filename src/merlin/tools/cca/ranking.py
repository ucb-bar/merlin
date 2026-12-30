"""Choose the next case to inspect, without predicting a speedup from unlike metrics."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    key: str
    cycles: int | None
    applicable: bool
    witnessed: bool
    cost_increase: bool = False


def rank(candidates):
    """Evidence first, then measured exposure. Prefer no known cost increase on ties.

    Callers must use a common workload and timing protocol. A missing measurement
    stays below a measured case. Stable keys break ties independently of discovery order.
    """
    return sorted((c for c in candidates if c.applicable),
                  key=lambda c: (not c.witnessed, c.cycles is None, -(c.cycles or 0), c.cost_increase, c.key))
