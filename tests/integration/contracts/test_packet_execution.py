"""Independent packet programs, including controls that a sequential simulation can miss."""

import struct

import numpy as np
import pytest

from examples.designs.vta.spec.isa_encoding import VtaEncoding
from merlin.contracts import load_design
from merlin.testgen.qualification.packets import plan, replay


def packet(op, **overrides):
    port = VtaEncoding.port
    values = {f.name: 0 for p in port.packets if p.name == op for f in p.fields}
    return port.pack(op, values | overrides)


def change(raw, **overrides):
    op, fields = VtaEncoding.port.unpack(raw)
    return packet(op, **(fields | overrides))


def program(seed, reset, revisit, padded):
    """Walk two rows, three columns. Check strided external buffers including untouched gaps."""
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, (8, 16), np.int8)
    w = rng.integers(-128, 128, (8, 16, 16), np.int8)
    a = rng.integers(-(2**31), 2**31, (8, 16), np.int32)
    # Force signed overflow at an interior tile, with a nonzero low byte.
    horizontal, top, bottom = (int(padded == i) for i in (1, 2, 3))
    x[2 - horizontal].fill(-127)
    w[2].fill(-127)
    a[2].fill(2**31 - 2)
    out = np.full((8, 16), 0x55, np.int8)
    visits = 2 if revisit else 1
    # GCC header layout, with a nonzero local base for each operand.
    table = struct.pack("<I", 1 | 2 << 11 | 3 << 22) * visits
    images = {"input": x.tobytes(), "weight": w.tobytes(), "acc": a.tobytes(),
              "output": out.tobytes(), "microcode": table}
    packets = (
        packet("LOAD", memory=2, sram=2, dram=1, rows=2 - top - bottom, columns=3 - 2 * horizontal,
               stride=4, top=top, bottom=bottom, left=horizontal, right=horizontal),
        packet("LOAD", memory=1, sram=3, dram=1, rows=2, columns=3, stride=4, push_next=1),
        packet("LOAD", memory=0, sram=1, columns=visits, rows=1),
        packet("LOAD", memory=3, sram=1, dram=1, rows=2, columns=3, stride=4),
        packet("GEMM", outer=2, inner=3, begin=1, end=1 + visits, dst_outer=3, src_outer=3,
               weight_outer=3, dst_inner=1, src_inner=1, weight_inner=1, reset=reset, pop_prev=1, push_next=1),
        packet("STORE", memory=4, sram=1, dram=1, rows=2, columns=3, stride=4, pop_prev=1, push_prev=1),
        packet("FINISH", pop_next=1),
    )
    for y in range(2):
        for j in range(3):
            idx = 1 + y * 4 + j
            zero = (horizontal and j != 1) or (top and y == 0) or (bottom and y == 1)
            lane = np.zeros_like(x[0]) if zero else x[idx - horizontal - 4 * top]
            dot = lane.astype(np.int64) @ w[idx].T
            total = a[idx] + visits * dot if not reset else dot + (a[idx] if visits == 1 else 0)
            out[idx] = total.astype(np.int8)
    return packets, images, out.tobytes()


@pytest.mark.parametrize("reset", [0, 1])
@pytest.mark.parametrize("revisit", [False, True])
@pytest.mark.parametrize("padded", [0, 1, 2, 3], ids=["none", "sides", "top", "bottom"])
def test_stream(padded, revisit, reset):
    design = load_design("examples/designs/vta/spec")
    packets, images, expected = program(19, reset, revisit, padded)
    assert plan(design, packets)[4].parents == (1, 3)
    result = replay(design, packets, images)
    assert result == images | {"output": expected}


def test_order_and_memory_refusals():
    design = load_design("examples/designs/vta/spec")
    stream, images, _ = program(23, 0, True, 1)

    def reject(reason, changes):
        packets = tuple(change(p, **changes[i]) if i in changes else p for i, p in enumerate(stream))
        with pytest.raises(ValueError, match=reason):
            replay(design, packets, images)

    reject("unbalanced", {4: {"pop_prev": 0}})
    reject("outstanding", {5: {"push_prev": 0}, 6: {"pop_next": 0}})
    reject("cyclic", {1: {"pop_next": 1}, 4: {"push_prev": 1}})
    # Signal after the first load, before the weights have been transferred.
    reject("unordered", {0: {"push_next": 1}, 6: {"pop_prev": 1}})
    reject("uninitialized", {2: {"sram": 3}})
    reject("external DMA", {5: {"stride": 30}})
    reject("oversized DMA", {0: {"rows": 65535}})
    for code in range(4, 8):
        unknown = (*stream[:4], packet("ALU", function=code, pop_prev=1, push_next=1), *stream[5:])
        with pytest.raises(ValueError, match="unique packet equation"):
            replay(design, unknown, images)


def lane_program(function, immediate, reset, *, repeat=False):
    """Compute row 0, then read its new value as the source of a different update."""
    left = np.array([-(2**31), -1, 0, 1, 2**31 - 1, 127, 128, 129,
                     -128, -129, -65535, 2**30, -12, 111, 42, 19], dtype=np.int32)
    right = np.array([-1, 1, 0, 15, 16, 17, 31, 32, -32, -33, 2, 99, -8, 12, 78, 8], dtype=np.int32)
    state = np.stack([left, right]).astype(np.int64)
    initial = state.astype("<i4").tobytes()
    # Two distinct source addresses. The upper ten bits of these micro-ops are ignored.
    visits = [(0, 1), (1, 0)] * (2 if repeat else 1)
    table = b"".join(struct.pack("<I", dst | (src << 11) | 0xFFC00000) for dst, src in visits)
    for dst, src in visits:
        x, y = state[dst], state[src] if immediate is None else np.full(16, immediate, np.int64)
        if function == 0:
            result = np.where(x < y, x, y)
        elif function == 1:
            result = np.where(x > y, x, y)
        elif function == 2:
            result = x + y
        elif function == 3:
            result = np.array([int(a) >> (int(b) & 31) if not (int(b) & 16)
                               else int(a) << (32 - (int(b) & 31)) for a, b in zip(x, y, strict=True)])
        else:
            raise ValueError("no ALU equation")
        state[dst] = result.astype(np.int32)
    images = {"input": bytes(16), "weight": bytes(256), "acc": initial,
              "output": bytes(32), "microcode": table}
    packets = (
        packet("LOAD", memory=0, rows=1, columns=len(visits), stride=len(visits)),
        packet("LOAD", memory=3, rows=1, columns=2, stride=2),
        packet("ALU", outer=1, inner=1, end=len(visits), function=function, use_immediate=int(immediate is not None),
               immediate_bits=(immediate or 0) & 0xFFFF, reset=reset, push_next=1),
        packet("STORE", memory=4, rows=1, columns=2, stride=2, pop_prev=1, push_prev=1),
        packet("FINISH", pop_next=1),
    )
    return packets, images, state.astype(np.int8).tobytes()


@pytest.mark.parametrize("function", range(4))
@pytest.mark.parametrize("immediate", [None, -32768, -5, 0, 8, 32767])
@pytest.mark.parametrize("reset", [0, 1])
def test_lane_writeback(function, immediate, reset):
    design = load_design("examples/designs/vta/spec")
    packets, images, expected = lane_program(function, immediate, reset, repeat=True)
    assert replay(design, packets, images) == images | {"output": expected}


def test_immediate_reads_a_physical_row_without_using_its_contents():
    design = load_design("examples/designs/vta/spec")
    packets, images, expected = lane_program(2, -7, 0)
    # Both destinations have initial data. The last accumulator row does not.
    images["microcode"] = b"".join(struct.pack("<I", dst | (2047 << 11)) for dst in (0, 1))
    assert replay(design, packets, images)["output"] == expected
    live = (*packets[:2], change(packets[2], use_immediate=0), *packets[3:])
    with pytest.raises(ValueError, match="uninitialized"):
        replay(design, live, images)


def test_declared_token_depth():
    from merlin.contracts.isa.pipeline import Pipeline

    design = load_design("examples/designs/vta/spec")
    assert {ch.capacity for ch in Pipeline.read(design).channels()} == {1024}

    def burst(n):
        # Both queues signal before consuming anything. Each releases the other
        # only if its first n signals all fit. A final token orders completion.
        return (
            *((packet("LOAD", memory=2, push_next=1),) * n),
            *((packet("GEMM", push_prev=1),) * n),
            *((packet("LOAD", memory=2, pop_next=1),) * n),
            *((packet("GEMM", pop_prev=1),) * n),
            packet("LOAD", memory=2, push_next=1),
            packet("FINISH", pop_prev=1),
        )

    config = design.software["programming"]["packet_pipeline"]
    assert len(plan(design, burst(9))) == 38
    # Exercise the smaller stream configuration used in C simulation.
    config["token_depth"] = 8
    assert len(plan(design, burst(8))) == 34
    with pytest.raises(ValueError, match="FIFO capacity"):
        plan(design, burst(9))
    del config["token_depth"]
    with pytest.raises(ValueError, match="positive token FIFO"):
        plan(design, burst(9))
    config["token_depth"] = False
    with pytest.raises(ValueError, match="positive token FIFO"):
        design.validate()


def synchronization_cases():
    """The handshake participates even if the address loop has no iterations."""
    packets, images, reference = program(19, 0, False, 0)
    for memory in (1, 2):
        yield (packets[0], change(packets[1], push_next=0), packet("LOAD", memory=memory, push_next=1),
               *packets[2:]), images, reference
    yield (*packets[:5], change(packets[5], push_prev=0), packet("STORE", memory=4, push_prev=1),
           packets[6]), images, reference
    for memory in (0, 3):
        yield (*packets[:4], change(packets[4], push_next=0), packet("LOAD", memory=memory, push_next=1),
               *packets[5:]), images, reference
    for op in ("ALU", "GEMM"):
        for begin, end, outer, inner in ((0, 0, 1, 1), (2, 1, 1, 1), (4, 5, 0, 1), (4, 5, 1, 0)):
            empty = packet(op, outer=outer, inner=inner, begin=begin, end=end, push_next=1)
            yield (*packets[:4], change(packets[4], push_next=0), empty, *packets[5:]), images, reference

    # The linear micro-op loader ignores the rectangle's height.
    yield (*packets[:2], change(packets[2], rows=0), *packets[3:]), images, reference
    for index, name in ((0, "input"), (3, "acc")):
        # The entire padded rectangle is zero-filled. Recompute the expected planes independently.
        out = bytearray(images["output"])
        for row in (1, 2, 3, 5, 6, 7):
            if name == "input":
                result = np.frombuffer(images["acc"], "<i4", 16, 64 * row)
            else:
                x = np.frombuffer(images["input"], "i1", 16, 16 * row).astype("i8")
                w = np.frombuffer(images["weight"], "i1", 256, 256 * row).reshape(16, 16)
                result = x @ w.T
            out[16 * row:16 * (row + 1)] = result.astype("i1").tobytes()
        for dims in ({"columns": 0, "left": 1, "right": 2}, {"rows": 0, "top": 1, "bottom": 1}):
            update = change(packets[index], **dims)
            yield (*packets[:index], update, *packets[index + 1:]), images, bytes(out)


def test_zero_trip_loops_do_not_skip_control_or_padding():
    design = load_design("examples/designs/vta/spec")
    for packets, images, expected in synchronization_cases():
        assert replay(design, packets, images)["output"] == expected
    packets, images, _ = next(synchronization_cases())
    missing = (*packets[:2], change(packets[2], push_next=0), *packets[3:])
    with pytest.raises(ValueError, match="unbalanced"):
        plan(design, missing)


@pytest.mark.parametrize("instruction", ["LOAD", "STORE", "FINISH", "ALU", "GEMM"])
@pytest.mark.parametrize("availability", ["reserved", "disabled"])
def test_unavailable_route(instruction, availability, tmp_path):
    from merlin.testgen.support.writeback import generate_updates

    design = load_design("examples/designs/vta/spec")
    mode = next(m for m in design.isa["instructions"] if m["id"] == instruction)
    mode["availability"] = availability
    stream, images, _ = program(23, 0, True, 1)
    for check in (design.validate, lambda: plan(design, stream), lambda: replay(design, stream, images),
                  lambda: generate_updates(tmp_path, design)):
        with pytest.raises(ValueError, match="unavailable|available"):
            check()


@pytest.mark.parametrize("mutation", ["selector", "engine", "remove", "store", "width", "alias", "depth"])
def test_pipeline_requires_reachable_typed_programs(mutation):
    design = load_design("examples/designs/vta/spec")
    routes = design.software["programming"]["packet_pipeline"]["routes"]
    compute = next(r for r in routes if r["instruction"] == "ALU")
    if mutation == "selector":
        compute["select"] = ["function", 4]
    elif mutation == "engine":
        compute["engine"] = "store"
    elif mutation == "remove":
        routes[:] = [r for r in routes if r["action"] != "execute"]
    elif mutation == "store":
        routes[:] = [r for r in routes if r["action"] != "write"]
    elif mutation == "width":
        memory = design.software["memories"]["input"]
        memory["row_elements"] *= 2
        memory["address_unit"]["bytes"] *= 2
    elif mutation == "alias":
        next(r for r in routes if r["storage"] == "weight")["storage"] = "input"
    else:
        design.software["memories"]["output"]["bytes"] //= 2
    with pytest.raises(ValueError, match="route|geometry|path|domains"):
        design.validate()


def test_reject_silent_buffer_construction_and_reversed_retirement():
    from examples.designs.vta.spec.isa import VtaISA

    design = load_design("examples/designs/vta/spec")
    stream, images, _ = program(23, 0, True, 1)
    for value in (32, True, [7] * 32):
        with pytest.raises(ValueError, match="bytes"):
            replay(design, stream, images | {"input": value})
    trace = VtaISA.trace()
    trace.issue("first", VtaISA.dependencies(stream[0]))
    with pytest.raises(ValueError, match="prior command"):
        trace.issue("second", VtaISA.dependencies(stream[1]))
    trace.retire("first")
    trace.issue("second", VtaISA.dependencies(stream[1]))


def test_starved_fetcher_blocks_an_otherwise_ready_producer():
    design = load_design("examples/designs/vta/spec")
    config = design.software["programming"]["packet_pipeline"]
    assert config["queue_depth"] == 512

    def burst(n):
        return (
            packet("LOAD", memory=2, pop_next=1),
            *((packet("LOAD", memory=2),) * (n - 2)),
            packet("LOAD", memory=2, push_next=1),
            packet("GEMM", push_prev=1),
            packet("FINISH", pop_prev=1),
        )

    # The head has left the FIFO to wait for its token. Another 512 fit.
    assert plan(design, burst(513))[0].parents == (513,)
    with pytest.raises(ValueError, match="command FIFO capacity"):
        plan(design, burst(514))
    del config["queue_depth"]
    with pytest.raises(ValueError, match="positive command FIFO"):
        plan(design, burst(514))
    config["queue_depth"] = False
    with pytest.raises(ValueError, match="positive command FIFO"):
        design.validate()
