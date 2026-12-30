"""Per-call payloads and address reuse from verified host transfers."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from merlin.contracts.isa.access import StridedBytes


@dataclass
class _Port:
    sizes: Counter = field(default_factory=Counter)
    rectangles: set[StridedBytes] = field(default_factory=set)
    ends: dict[int, int] = field(default_factory=dict)
    complete: bool = True
    broadcast_bytes: int = 0

    def record(self, tile: StridedBytes, *, track_reads: bool):
        self.sizes[tile.rows * tile.width] += 1
        if track_reads and not tile.stride:
            # One source row names several equal rows within this command.
            # How many times a device actually fetches it requires counters.
            self.broadcast_bytes += (tile.rows - 1) * tile.width
        if not track_reads or not self.complete or tile in self.rectangles:
            return
        self.rectangles.add(tile)
        for start, stop in tile.intervals():
            self.ends[start] = max(stop, self.ends.get(start, stop))
            # Profiling must never exhaust memory or change a proof verdict.
            if max(len(self.ends), len(self.rectangles)) > 65536:
                self.ends.clear()
                self.rectangles.clear()
                self.complete = False
                return

    def summary(self):
        total = sum(width * count for width, count in self.sizes.items())
        result = dict(commands=self.sizes.total(), bytes=total,
                      commands_by_bytes={str(k): v for k, v in sorted(self.sizes.items())})
        if self.broadcast_bytes:
            result.update(broadcast_bytes=self.broadcast_bytes,
                          source_bytes_before_broadcast=total - self.broadcast_bytes)
        if not self.complete:
            result["reuse_unavailable"] = "address tracking budget exceeded"
        elif self.rectangles:
            unique, end = 0, None
            for start, stop in sorted(self.ends.items()):
                end = start if end is None else max(start, end)
                unique += max(0, stop - end)
                end = max(end, stop)
            result.update(unique_bytes=unique, repeated_bytes=total - unique,
                          repeated_rectangles=self.sizes.total() - len(self.rectangles))
        return result


class Transfers:
    """Count logical bytes by ABI port. Equal addresses do not imply safe retention."""

    def __init__(self):
        self.groups = defaultdict(_Port)

    def read(self, ports, tile):
        # A read through aliased inputs is a single transfer.
        group = "input_" + "_".join(map(str, ports)) if ports else "auxiliary"
        self.groups[group].record(tile, track_reads=True)

    def write(self, tile):
        self.groups["output"].record(tile, track_reads=False)

    def zero(self, size):
        self.groups["zero_fill"].sizes[size] += 1

    def summary(self):
        return {name: port.summary() for name, port in sorted(self.groups.items())}


class LoadDependencies:
    """Minimum subset of existing fences for unordered row overwrites, in issue order.

    A row consumer waits for its load. A conflicting second load with no
    intervening consumer needs a fence somewhere between the two loads.
    These are intervals. On encountering the first uncovered interval,
    choosing its rightmost available fence covers at least as many future
    intervals as an earlier choice. Keep the verifier's own state separate.
    """

    def __init__(self):
        self.pending = {}
        self.barriers = 0
        self.selected = 0
        self.overwrites = 0
        self.complete = True

    def wait(self, row):
        self.pending.pop(row, None)

    def load(self, row, value):
        if row in self.pending:
            seen, previous = self.pending[row]
            if seen >= self.selected and previous != value:
                if seen == self.barriers:
                    self.complete = False
                    return
                self.selected = self.barriers
                self.overwrites += 1
        self.pending[row] = self.barriers, value

    def summary(self):
        if not self.complete or not self.barriers:
            return {"status": "unavailable"}
        # The last mandatory completion occurs after all conflicting loads.
        return {"scope": "unordered_row_overwrites_and_call_return",
                "observed": self.barriers, "overwrite_fences": self.overwrites,
                "completion_fences": 1, "minimum_in_scope": self.overwrites + 1}
