"""Lane ownership in a row-addressed local store, in command issue order."""

from collections import defaultdict
from typing import NamedTuple

from .semantic import Lifetimes


class Span(NamedTuple):
    start: int
    stop: int
    producer: int
    completed: int | None


class RowVersions:
    """Disjoint lane intervals for each row. A wait retires only surviving writes."""

    def __init__(self):
        self.owners = {}
        self.pending = defaultdict(set)
        self.live = Lifetimes()

    def clear(self):
        self.live.clear()
        self.pending.clear()
        self.owners.clear()

    def complete(self, channel, seq):
        for key, producer in self.pending.pop(channel, ()):
            if key in self.owners:
                self.owners[key] = [
                    span._replace(completed=seq) if span.producer == producer else span
                    for span in self.owners[key]
                ]

    def write(self, seq, region, channel):
        start = region.get("column_start", 0)
        stop = start + (region.get("columns") or 0)
        partial = "column_start" in region and 0 <= start < stop
        for i in range(*region["rows"]):
            key = region["memory"], i
            spans = self.owners.get(key, ())
            # A rectangular effect without a mask cannot establish that other
            # lanes were preserved. Only explicit intervals leave survivors.
            keep = []
            conflict = False
            for old in spans:
                if partial and (old.stop <= start or stop <= old.start) and old.stop > old.start:
                    keep.append(old)
                    continue
                if old.completed is None and old.producer != seq:
                    conflict = True
                if partial and old.start < start:
                    keep.append(old._replace(stop=start))
                if partial and stop < old.stop:
                    keep.append(old._replace(start=stop))
            if conflict:
                # No wait can recover the order of competing definitions.
                for old in spans:
                    self.live.finish((*key, old.producer), seq)
                self.owners[key] = [Span(0, 0, -1, None)]
                continue
            remaining = {s.producer for s in keep}
            for old in spans:
                if old.producer != seq and old.producer not in remaining:
                    self.live.finish((*key, old.producer), seq)
            if partial:
                self.live.split(key)
            self.live.last[*key, seq] = (seq, seq)
            keep.append(Span(start, stop, seq, seq if channel is None else None))
            self.owners[key] = keep
            if channel is not None:
                self.pending[channel].add((key, seq))

    def read(self, seq, region):
        """Return all reaching (writer, completion) pairs, or one reason to abstain."""
        width = region.get("columns")
        start = region.get("column_start", 0)
        if not width or width < 0 or start < 0:
            return (), "unknown_footprint"
        used = {}
        for i in range(*region["rows"]):
            key = region["memory"], i
            spans = self.owners.get(key)
            if not spans:
                return (), "missing_producer"
            covered = 0
            for span in spans:
                overlap = min(start + width, span.stop) - max(start, span.start)
                if span.completed is None and (overlap > 0 or span.start == span.stop):
                    return (), "completion_unproved"
                if overlap > 0:
                    covered += overlap
                    used[*key, span.producer] = span.completed
            if covered != width:
                return (), "width_unproved"
        if not used:
            return (), "unknown_footprint"
        # Commit a use only after checking every lane on every requested row.
        for key in used:
            self.live.last[key] = (key[-1], seq)
        return {(key[-1], end) for key, end in used.items()}, None
