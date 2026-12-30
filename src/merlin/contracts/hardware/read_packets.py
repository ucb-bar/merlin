"""Naturally aligned read requests for a contiguous row of useful bytes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

from ..views import Record
from .configuration import DMA


class ReadRequest(NamedTuple):
    address: int
    size: int
    offset: int
    payload: int


@dataclass(frozen=True)
class GreedyReads:
    """Maximize useful bytes on this request. Break ties in favor of the smaller packet."""

    sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if (not self.sizes or not isinstance(self.sizes, tuple)
                or any(type(s) is not int or s < 1 or s & (s - 1) for s in self.sizes)
                or tuple(sorted(set(self.sizes))) != self.sizes):
            raise ValueError("expected increasing power-of-two read sizes in bytes")

    @classmethod
    def from_dma(cls, dma: DMA) -> GreedyReads:
        first = max(dma.beat_bytes, dma.aligned_to)
        if any(n & (n - 1) for n in (dma.beat_bytes, dma.aligned_to)):
            raise ValueError("aligned read sizing requires power-of-two beats and alignment")
        return cls(tuple(1 << i for i in range(first.bit_length() - 1, dma.max_bytes.bit_length())))

    def record(self) -> Record:
        return {"selection": "max_payload_then_smallest", "alignment": "natural", "sizes": list(self.sizes)}

    @classmethod
    def parse(cls, record: Record) -> GreedyReads:
        match record:
            case {"sizes": list(sizes)}:
                result = cls(tuple(sizes))
            case _:
                raise ValueError("expected a read packet declaration")
        if result.record() != record:
            raise ValueError("unsupported read packet selection or alignment")
        return result

    def packet(self, address: int, remaining: int) -> ReadRequest:
        if type(address) is not int or address < 0 or type(remaining) is not int or remaining <= 0:
            raise ValueError("expected an unsigned byte address and a positive remaining byte count")
        best = 0
        for size in self.sizes:
            offset = address % size
            usable = min(remaining, size - offset)
            if usable > best:
                selected = ReadRequest(address - offset, size, offset, usable)
                best = usable
                if best == remaining:
                    break
        return selected

    def row(self, address: int, length: int) -> Iterator[ReadRequest]:
        """The next address advances by the payload, which may be shorter than the request."""
        while True:
            packet = self.packet(address, length)
            yield packet
            address += packet.payload
            length -= packet.payload
            if not length:
                return
