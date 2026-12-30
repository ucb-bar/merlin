"""Read every byte plane of a connected product and accumulator update."""

import itertools
import struct

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.testgen.qualification.packets import replay
from tests.integration.contracts.test_packet_execution import change, packet


def _wrap(value):
    return (value + 2**31) % 2**32 - 2**31


def _alu(fn, a, b):
    if fn == 0:
        return np.minimum(a, b)
    if fn == 1:
        return np.maximum(a, b)
    if fn == 2:
        return _wrap(a + b)
    shift = ((b & 31) + 16) % 32 - 16
    return _wrap(np.where(shift >= 0, a >> shift.clip(0), a << (-shift).clip(0)))


def _op(dst, src, weight=0):
    return struct.pack("<I", dst | src << 11 | weight << 22)


def connected(seed, reset, fn, repeats, tied):
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, (2, 16), np.int8)
    w = rng.integers(-128, 128, (2, 16, 16), np.int8)
    acc = rng.integers(-(2**31), 2**31, (2, 16), np.int32)
    acc[0, :4] = [2**31 - 1, -(2**31), -1, 0]
    out = np.full((24, 16), 0xAB, np.uint8)

    # Stride zero duplicates both tiles on chip. Each dot product executes twice.
    uops = (_op(0, 0) + _op(0, 2, 2) + _op(0, 0 if tied else 1, 1023)
            + _op(1, 1 if tied else 0, 511) + _op(0, 0, 1023))
    images = {"input": x.tobytes(), "weight": w.tobytes(), "acc": acc.astype("<i4").tobytes(),
              "microcode": uops, "output": out.tobytes()}
    commands = [
        packet("LOAD", memory=2, rows=2, columns=2, stride=0),
        packet("LOAD", memory=1, rows=2, columns=2, stride=0, push_next=1),
        packet("LOAD", memory=0, rows=1, columns=5),
        packet("LOAD", memory=3, rows=2, columns=2, stride=0),
        packet("GEMM", outer=2, inner=2, dst_outer=2, dst_inner=1, src_outer=1,
               weight_inner=1, begin=0, end=2, reset=reset, pop_prev=1),
        packet("ALU", function=fn, outer=2, inner=repeats, dst_outer=2,
               src_outer=2, begin=2, end=4, push_next=1),
    ]
    state = np.tile(acc.astype(np.int64), (2, 1))
    for i, j in itertools.product(range(2), repeat=2):
        dot = x[i].astype(np.int64) @ w[j].T
        state[2 * i + j] = 0 if reset else _wrap(state[2 * i + j] + 2 * dot)
    for base in (0, 2):
        for _ in range(repeats):
            for j in (0, 1):
                src = j if tied else 1 - j
                state[base + j] = _alu(fn, state[base + j], state[base + src])

    # Compare to a byte view of the *unshifted* reference, including untouched holes.
    planes = state.astype("<i4").view(np.uint8).reshape(2, 2, 16, 4)
    out.reshape(4, 2, 3, 16)[:, :, :2] = planes.transpose(3, 0, 1, 2)
    for k in range(4):
        commands.append(packet("STORE", memory=4, rows=2, columns=2, stride=3,
                               dram=6 * k, pop_prev=1, push_prev=1))
        if k != 3:
            commands.append(packet("ALU", function=3, outer=2, inner=2, dst_outer=2, dst_inner=1,
                                   begin=4, end=5, use_immediate=1, immediate_bits=8, pop_next=1, push_next=1))
    commands.append(packet("FINISH", pop_next=1))
    return tuple(commands), images, out.tobytes()


def connected_cases():
    for args in itertools.product((1337, 3792), (0, 1), range(4), (1, 3, 5), (False, True)):
        yield connected(*args)


def test_four_plane_readout():
    design = load_design("examples/designs/vta/spec")
    for packets, images, expected in connected_cases():
        assert replay(design, packets, images) == images | {"output": expected}


def test_balanced_channels_can_still_overwrite_the_low_plane():
    design = load_design("examples/designs/vta/spec")
    packets, images, _ = connected(1337, 0, 2, 3, False)
    raced = (*packets[:6], change(packets[6], push_prev=0), change(packets[7], pop_next=0), *packets[8:])
    with pytest.raises(ValueError, match="unordered"):
        replay(design, raced, images)
