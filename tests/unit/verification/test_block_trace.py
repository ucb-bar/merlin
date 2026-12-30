"""An ordered response queue, a packing pair and independently stalled scale ports."""

from dataclasses import replace

import pytest

from merlin.contracts.isa.block_stream import BlockDrain
from merlin.contracts.isa.blocks import BlockWalk
from merlin.verification.block_trace import BlockCycle, check_conversion

WALK = BlockWalk(2, 4, elements=4, input_lanes=4, output_lanes=4, packing=2, tile=None)
TRACE = (
    BlockCycle(read=6),
    BlockCycle(read=7),
    BlockCycle(reply=6),
    BlockCycle(reply=7, accept=True),
    BlockCycle(discard=True, accept=True),
    BlockCycle(discard=False, put=(0, 2)),
    BlockCycle(write=9, put=(0, 1)),
    BlockCycle(flushing=True, outstanding=True),
    BlockCycle(mirror=0, flushing=True, outstanding=True),
    BlockCycle(outstanding=True),
    BlockCycle(),
    BlockCycle(idle=True),
)


def check(trace, **overrides):
    args = {"lanes": 4, "src": 6, "dst": 9, "host_bytes": 2, "mirror_bytes": 2}
    return check_conversion(trace, WALK, BlockDrain(read_slots=2, delay=1), **(args | overrides))


def test_visibility_includes_both_ports_and_drain():
    receipt = check(TRACE)
    assert (receipt.beats, receipt.peak_reads, receipt.last_write, receipt.idle) == (2, 2, 7, 12)
    with pytest.raises(ValueError, match="missing conversion completion"):
        check(TRACE[:-1])
    with pytest.raises(ValueError, match="extends past"):
        check((*TRACE, BlockCycle()))
    with pytest.raises(ValueError, match="unexpected resident"):
        check(TRACE, mirror_bytes=None)
    with pytest.raises(ValueError, match="overflow"):
        check_conversion(TRACE, WALK, BlockDrain(read_slots=1, delay=1),
                         lanes=4, src=6, dst=9, host_bytes=2, mirror_bytes=2)


@pytest.mark.parametrize("index,mutation,detail", [
    (0, {"read": 7}, "source row"),
    (2, {"reply": 7}, "out-of-order"),
    (0, {"accept": True}, "input before"),
    (1, {"put": (0, 1)}, "precedes"),
    (4, {"discard": False}, "packed-row tag"),
    (6, {"write": 8}, "code row"),
    (6, {"put": (0, 2)}, "duplicate"),
    (5, {"put": (0, 4)}, "invalid scale"),
    (8, {"mirror": None}, "before all scales"),
    (9, {"idle": True}, "premature"),
    (11, {"outstanding": True}, "activity after"),
])
def test_reject_wrong_rows_partial_writes_and_premature_release(index, mutation, detail):
    trace = list(TRACE)
    trace[index] = replace(trace[index], **mutation)
    with pytest.raises(ValueError, match=detail):
        check(trace)


def test_multi_group_beat_spans_a_pair_of_partial_tiles():
    walk = BlockWalk(2, 16, elements=4, input_lanes=4, output_lanes=4, packing=2, tile=4)
    assert list(walk.beats(8)) == [
        (range(2), ()), (range(4, 6), (0, 4)),
        (range(2, 4), ()), (range(6, 8), (8, 12)),
    ]
    with pytest.raises(ValueError, match="whole beats"):
        list(walk.beats(12))
