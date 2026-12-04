"""Synchronous single-arena placement adapted from Merlin 4a77fcdb3.

Host callbacks borrow their operands until they return. A slot is live from
the producing call through its final consuming call, inclusive.
"""


def workspace_frames(graph, types, alignment, *, compact):
    """Return aligned offsets for nonempty results and the required byte extent."""
    intervals, sizes, old_offsets = {}, {}, {}
    blocks, free = {}, []
    extent = 0
    for call, step in enumerate(graph.steps):
        for slot in step.outputs:
            size = -(-types[slot].nbytes // alignment) * alignment
            if not size:
                continue
            block = next((block for block in free if block[1] >= size), None)
            if block is None:
                block = (extent, size)
                extent += size
            else:
                free.remove(block)
            old_offsets[slot], blocks[slot] = block[0], block
            if compact:
                intervals[slot] = (call, len(graph.steps))
                sizes[slot] = size
        for slot in step.release:
            if slot in blocks:
                free.append(blocks.pop(slot))
                if compact:
                    intervals[slot] = (intervals[slot][0], call)
    if not compact:
        return old_offsets, extent

    offsets = {}
    peak = 0
    # Long-lived results get first choice. Short-lived slots can reuse gaps
    # between roots even when the previously released frame was larger.
    for slot in sorted(intervals, key=lambda key: (-intervals[key][1], intervals[key][0])):
        first, last = intervals[slot]
        occupied = sorted((pos, pos + sizes[other]) for other, pos in offsets.items()
                          if intervals[other][0] <= last and first <= intervals[other][1])
        pos = 0
        for begin, end in occupied:
            if pos + sizes[slot] <= begin:
                break
            pos = max(pos, end)
        offsets[slot] = pos
        peak = max(peak, pos + sizes[slot])
    if peak >= extent:
        return old_offsets, extent

    # Check the witness directly against the linked call and release order.
    live = {}
    for step in graph.steps:
        for slot in step.outputs:
            if slot in offsets:
                lo, hi = offsets[slot], offsets[slot] + sizes[slot]
                if lo < 0 or lo % alignment or hi > peak or any(lo < b and a < hi for a, b in live.values()):
                    raise ValueError("invalid static workspace placement")
                live[slot] = (lo, hi)
        for slot in step.release:
            live.pop(slot, None)
    return offsets, peak
