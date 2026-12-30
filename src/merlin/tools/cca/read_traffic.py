"""Conditional read traffic of a checked, row-addressed command schedule.

Each argument gets one base residue shared by all of its rows. A command may
require multiple requests, and each request can read more than the payload.
This describes the mover interface before caches, coalescing or arbitration.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

from merlin.contracts.hardware.read_packets import GreedyReads
from merlin.contracts.views import Record


def shared_rule(transfers: Record) -> GreedyReads | None:
    """The schedule does not identify which mover handles each load."""
    rules = [m.get("read_packets") for m in transfers.values()]
    if not rules or rules[0] is None or any(rule != rules[0] for rule in rules):
        return None
    return GreedyReads.parse(rules[0])


@lru_cache(maxsize=8192)
def _cost(rule: GreedyReads, residue: int, length: int) -> tuple[int, int]:
    first = rule.packet(residue, length)
    size = rule.sizes[-1]
    # The first request either finished the row or reached a size boundary.
    full, tail = divmod(length - first.payload, size)
    last = rule.packet(0, tail).size if tail else 0
    return 1 + full + bool(tail), first.size + full * size + last


class ReadTraffic:
    def __init__(self, rule: GreedyReads):
        self.rule = rule
        self.period = rule.sizes[-1]
        self.rows: dict[str, Counter[tuple[int, int, bool]]] = defaultdict(Counter)

    def add(self, tensor: str, offset: int, width: int, *, prefix: bool) -> None:
        self.rows[tensor][offset % self.period, width, prefix] += 1

    def _at(self, tensor: str, base: int) -> Counter[str]:
        counts: Counter[str] = Counter()
        for (residue, width, prefix), n in self.rows[tensor].items():
            packets, size = _cost(self.rule, (residue + base) % self.period, width)
            counts["payload_bytes"] += width * n
            counts["packets"] += packets * n
            counts["packet_bytes"] += size * n
            counts["overfetch_bytes"] += (size - width) * n
            counts["prefix_packets"] += packets * n * prefix
            counts["prefix_packet_bytes"] += size * n * prefix
        return counts

    def describe(self) -> Record:
        aligned = {name: self._at(name, 0) for name in self.rows}
        totals: Counter[str] = Counter()
        for values in aligned.values():
            totals.update(values)
        result: Record = {
            "scope": "row_requests_before_cache",
            "base_alignment_assumed": self.period,
            "rule": self.rule.record(),
            "aligned": dict(totals),
            "by_argument": {k: dict(v) for k, v in aligned.items()},
        }
        # Avoid an unbounded search for designs with very large packets.
        if self.period * sum(map(len, self.rows.values())) <= 65_536:
            low = high = 0
            for name in self.rows:
                sizes = [self._at(name, base)["packet_bytes"] for base in range(self.period)]
                low += min(sizes)
                high += max(sizes)
            result["independent_base_byte_range"] = [low, high]
        return result


def cost_change(before: Record, after: Record) -> Record:
    """Report the tradeoff at a common alignment separately from the trial policy."""
    a, b = (view.get("read_traffic") for view in (before, after))
    if not a or not b or a["rule"] != b["rule"]:
        return {}
    return {"aligned_read_change": {
        "base_alignment_assumed": a["base_alignment_assumed"],
        "delta": {k: b["aligned"][k] - v for k, v in a["aligned"].items()},
    }}
