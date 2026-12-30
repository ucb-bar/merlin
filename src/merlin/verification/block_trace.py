"""Check accepted conversion handshakes without assuming a fixed memory latency."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from merlin.contracts.isa.block_stream import BlockDrain
from merlin.contracts.isa.blocks import BlockWalk


@dataclass(frozen=True, kw_only=True)
class BlockCycle:
    """Accepted transfers, sampled from launch + 1 through the first idle cycle.

    Row addresses are absolute. The two scale addresses are byte offsets
    from their respective bases. A return flag distinguishes an intermediate
    packed row (discard) from a completed result.
    """

    read: int | None = None
    reply: int | None = None
    accept: bool = False
    discard: bool | None = None
    write: int | None = None
    put: tuple[int, int] | None = None  # aligned byte offset and lane mask
    mirror: int | None = None
    flushing: bool = False
    outstanding: bool = False
    idle: bool = False


@dataclass(frozen=True)
class ConversionReceipt:
    beats: int
    reads: int
    writes: int
    peak_reads: int
    last_write: int
    idle: int


def check_conversion(
    trace: Iterable[BlockCycle], walk: BlockWalk, drain: BlockDrain, *,
    lanes: int, src: int, dst: int, host_bytes: int, mirror_bytes: int | None,
) -> ConversionReceipt:
    """Replay a block-major conversion. Queue responses and scale writes may stall independently."""
    widths = (host_bytes,) if mirror_bytes is None else (host_bytes, mirror_bytes)
    if any(type(n) is not int or n <= 0 for n in widths):
        raise ValueError("expected positive scale port widths")
    if walk.conflict(src, dst):
        raise ValueError("possible destructive input overlap")
    beats = list(walk.beats(lanes))
    expected = deque(src + r for reads, _ in beats for r in reads)
    inflight: deque[int] = deque()
    pending: deque[int] = deque()
    scales = walk.rows * (walk.columns // walk.elements)
    host, local = set(range(scales)), set(range(scales)) if mirror_bytes is not None else set()
    peak = replies = accepted = returned = writes = last = idle = 0

    def require(condition: bool, detail: str) -> None:
        if not condition:
            raise ValueError(f"cycle {cycle}: {detail}")

    def scale(offset: int, width: int, mask: int, remaining: set[int]) -> None:
        require(offset >= 0 and offset % width == 0 and 0 < mask < 1 << width, "invalid scale write")
        for i in range(width):
            if mask & (1 << i):
                index = offset + i
                require(index in remaining, f"duplicate or unexpected scale byte {index}")
                group, row = divmod(index, walk.rows)
                beat = group // (lanes // walk.elements) * walk.rows + row
                require(beat < accepted, f"scale byte {index} precedes its source")
                remaining.remove(index)

    for cycle, event in enumerate(trace, start=1):
        require(not idle or cycle == idle, "trace extends past first idle")
        require(event.idle == (cycle == idle), "premature or missing idle after code and scale drain")
        if event.idle:
            require(event == BlockCycle(idle=True), "activity after completion")
            continue
        if event.read is not None:
            require(len(inflight) < drain.read_slots, "read queue overflow")
            require(bool(expected) and event.read == expected.popleft(), "unexpected source row")
        if event.reply is not None:
            require(bool(inflight) and event.reply == inflight.popleft(), "out-of-order read response")
            replies += 1
        if event.read is not None:
            inflight.append(event.read)
            peak = max(peak, len(inflight))
        if event.accept:
            require(accepted < len(beats), "extra converter input")
            replies -= len(beats[accepted][0])
            require(replies >= 0, "input before all its rows arrived")
            accepted += 1
        if event.discard is not None:
            require(returned < accepted, "extra converter output")
            rows = beats[returned][1]
            require(event.discard == (not rows), "wrong packed-row tag")
            pending.extend(dst + r for r in rows)
            returned += 1
        if event.write is not None:
            require(bool(pending) and event.write == pending.popleft(), "unexpected code row")
            writes += 1
            if returned == len(beats) and not pending:
                last = cycle
        if event.put is not None:
            offset, mask = event.put
            scale(offset, host_bytes, mask, host)
        if event.mirror is not None:
            if mirror_bytes is None:
                raise ValueError(f"cycle {cycle}: unexpected resident write")
            scale(event.mirror, mirror_bytes, (1 << mirror_bytes) - 1, local)
        if last and cycle > last + drain.delay and not (event.flushing or event.outstanding):
            require(not host and not local, "drain released before all scales arrived")
            idle = cycle + 1

    if not idle or cycle != idle:
        raise ValueError("missing conversion completion")
    return ConversionReceipt(accepted, walk.rows * walk.columns // walk.input_lanes, writes, peak, last, idle)
