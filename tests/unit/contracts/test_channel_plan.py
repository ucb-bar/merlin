"""Check the partial order against a small, independent finite-state machine."""

from functools import cache
from itertools import product

import pytest

from merlin.contracts.hardware.channels import (
    Channel,
    ChannelTrace,
    Handshake,
    order_channels,
)


def reachable(left, right, depth):
    """Try firing each enabled engine in turn. Even steps wait, odd steps signal."""
    queues = (left, right)

    @cache
    def visit(steps, pending):
        if steps == (2 * len(left), 2 * len(right)):
            return pending == (0, 0)
        for side, step in enumerate(steps):
            index, phase = divmod(step, 2)
            if index == len(queues[side]):
                continue
            taken, sent = queues[side][index]
            after = list(pending)
            if phase == 0:
                after[1 - side] -= taken
            else:
                after[side] += sent
            if min(after) < 0 or max(after) > depth:
                continue
            progress = list(steps)
            progress[side] += 1
            if visit(tuple(progress), tuple(after)):
                return True
        return False

    return visit((0, 0), (0, 0))


def queue(source, dest, flags):
    return tuple(Handshake(source, (dest,) if wait else (), (dest,) if send else ()) for wait, send in flags)


@pytest.mark.parametrize("depth", [1, 2])
def test_all_balanced_three_command_queues(depth):
    variants = list(product(product((0, 1), repeat=2), repeat=3))
    channels = Channel("x", "y", depth), Channel("y", "x", depth)
    checked = 0
    for left, right in product(variants, repeat=2):
        if tuple(map(sum, zip(*left, strict=True))) != tuple(map(sum, zip(*right, strict=True)))[::-1]:
            continue
        checked += 1
        ops = queue("x", "y", left) + queue("y", "x", right)
        if not reachable(left, right, depth):
            with pytest.raises(ValueError, match="cyclic"):
                order_channels(channels, ops)
            continue
        order = order_channels(channels, ops)
        trace = ChannelTrace(*channels)
        for event in order.events:
            i = event.packet
            if event.phase == "issue":
                trace.issue(str(i), ops[i])
            else:
                trace.retire(str(i))
        trace.finish()
    assert checked == 400


def test_credit_does_not_publish_data():
    # Issue of y[0] frees space for x[1]. Its retirement is not a dependency.
    ops = queue("x", "y", [(0, 1), (0, 1)]) + queue("y", "x", [(1, 0), (1, 0)])
    schedule = order_channels((Channel("x", "y", 1),), ops)
    assert schedule.parents == ((), (0,), (0,), (1, 2))
    events = [(e.packet, e.phase) for e in schedule.events]
    assert events.index((2, "issue")) < events.index((1, "retire"))


def can_drain(stream, capacity):
    """Explore a single fetcher with two FIFOs, one worker per FIFO and one token per direction."""
    @cache
    def visit(pc, queues, workers, tokens):
        if pc == len(stream) and not any(queues) and workers == (None, None):
            return not any(tokens)
        if pc < len(stream):
            dst, _, _ = stream[pc]
            if len(queues[dst]) < capacity:
                enqueued = list(queues)
                enqueued[dst] += (pc,)
                if visit(pc + 1, tuple(enqueued), workers, tokens):
                    return True
        for i, worker in enumerate(workers):
            pending, running, after = list(queues), list(workers), list(tokens)
            if worker is None:
                if not queues[i]:
                    continue
                index, *rest = queues[i]
                pending[i] = tuple(rest)
                running[i] = (index, False)
            else:
                index, issued = worker
                _, wait, send = stream[index]
                if issued:
                    after[i] += send
                    running[i] = None
                else:
                    after[1 - i] -= wait
                    running[i] = (index, True)
                if min(after) < 0 or max(after) > 1:
                    continue
            if visit(pc, tuple(pending), tuple(running), tuple(after)):
                return True
        return False

    result = visit(0, ((), ()), (None, None), (0, 0))
    visit.cache_clear()
    return result


@pytest.mark.parametrize("capacity", [1, 2])
def test_independent_fetch_backpressure(capacity):
    channels = Channel("x", "y", 1), Channel("y", "x", 1)
    options = list(product(range(2), repeat=2))
    checked = blocked = 0
    # Three commands on x, two on y. Try every possible placement of y and every balanced handshake.
    for sides in product(range(2), repeat=5):
        if sum(sides) != 2:
            continue
        for flags in product(options, repeat=5):
            stream = tuple((side, *ctrl) for side, ctrl in zip(sides, flags, strict=True))
            if any(sum(wait for i, wait, _ in stream if i == side) !=
                   sum(send for i, _, send in stream if i != side) for side in range(2)):
                continue
            commands = tuple(queue("xy"[i], "yx"[i], [(wait, send)])[0] for i, wait, send in stream)
            checked += 1
            if can_drain(stream, capacity):
                result = order_channels(channels, commands, queue_depth=capacity)
                assert result.parents == order_channels(channels, commands).parents
                continue
            with pytest.raises(ValueError, match="cyclic"):
                order_channels(channels, commands, queue_depth=capacity)
            blocked += int(capacity == 1 and can_drain(stream, 2))
    assert checked == 1000
    assert bool(blocked) == (capacity == 1)
