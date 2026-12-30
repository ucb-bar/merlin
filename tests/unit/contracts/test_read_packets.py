"""Selection semantics on an independent bus geometry."""

import pytest

from merlin.contracts.hardware.configuration import DMA
from merlin.contracts.hardware.read_packets import GreedyReads, ReadRequest
from merlin.contracts.programming import Mover


def test_packet_tie_and_alignment():
    bus = DMA(max_bytes=24, address_bits=40, beat_bytes=4, aligned_to=2)
    policy = GreedyReads.from_dma(bus)
    assert policy.sizes == (4, 8, 16)
    assert policy.packet(14, 4) == ReadRequest(12, 4, 2, 2)
    assert list(policy.row(14, 21)) == [
        ReadRequest(12, 4, 2, 2),
        ReadRequest(16, 16, 0, 16),
        ReadRequest(32, 4, 0, 3),
    ]
    assert list(policy.row(5, 8)) == [ReadRequest(0, 16, 5, 8)]
    assert "read_packets" not in Mover.symmetric("stream", bus).record()
    configured = Mover.symmetric("stream", bus, read_packets=policy).record()
    assert GreedyReads.parse(configured["read_packets"]) == policy
    configured["read_packets"]["selection"] = "largest"
    with pytest.raises(ValueError, match="selection"):
        GreedyReads.parse(configured["read_packets"])


@pytest.mark.parametrize("sizes", [(), (4, 4), (8, 4), (3,), (0,), (-1,), (True,), (4.0,)])
def test_malformed_sizes(sizes):
    with pytest.raises(ValueError, match="power-of-two"):
        GreedyReads(sizes)


@pytest.mark.parametrize("beat,alignment", [(3, 1), (4, 3), (32, 1), (1, 32)])
def test_invalid_bus(beat, alignment):
    with pytest.raises(ValueError, match="power-of-two"):
        GreedyReads.from_dma(DMA(max_bytes=16, address_bits=32, beat_bytes=beat, aligned_to=alignment))


@pytest.mark.parametrize("address,length", [(1, 0), (0, -1), (-1, 2), (0, True), (0.5, 1)])
def test_invalid_read(address, length):
    with pytest.raises(ValueError, match="unsigned byte address"):
        list(GreedyReads((4,)).row(address, length))
