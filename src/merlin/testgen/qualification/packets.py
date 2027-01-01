"""Check packet execution from declared queues, DMA geometry and local equations.

Queues retire in order. FIFO tokens order different engines. A legal topological
order alone does not prove that every read sees a uniquely determined value.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import prod
from typing import Literal

import numpy as np

from merlin.contracts.hardware.channels import order_channels
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.pipeline import Pipeline, Route, TileDMA
from merlin.contracts.kernels import Kernel, kernels
from merlin.contracts.model import Design

from .indexed import Array
from .writeback import packet_rows, tile_update


@dataclass(frozen=True)
class Command:
    packet: bytes
    fields: dict[str, int]
    route: Route
    parents: tuple[int, ...]
    ancestors: int
    kernel: Kernel | None = None


def plan(design: Design, packets: tuple[bytes, ...]) -> dict[int, Command]:
    """Preserve queue order and pair each wait with its corresponding producer."""
    return _plan(design, Pipeline.read(design), packets)


def _plan(design: Design, pipe: Pipeline, packets: tuple[bytes, ...]) -> dict[int, Command]:
    modes = design.isa["instructions"]
    if not 1 <= len(packets) <= 4096:
        raise ValueError("expected a bounded packet sequence")
    layout = {(m["width"], m["byteorder"]) for m in modes}
    if len(layout) != 1:
        raise ValueError("expected uniform packet framing")
    width, order = layout.pop()
    operations = kernels(design)
    handshakes = []
    actions = []
    for i, packet in enumerate(packets):
        if not isinstance(packet, bytes) or len(packet) * 8 != width:
            raise ValueError("expected one complete packet")
        name, fields = decode(modes, int.from_bytes(packet, order))
        encode(modes, name, fields)
        route, handshake = pipe.route(name, fields)
        kernel = None
        if route.action == "execute":
            matches = [k for k in operations if k.instruction == name and k.program and k.program.selected(fields)]
            if len(matches) != 1:
                raise ValueError(f"packet {i}: expected a unique packet equation")
            kernel, = matches
        if (route.action == "complete") != (i == len(packets) - 1):
            raise ValueError("expected exactly one final completion")
        handshakes.append(handshake)
        actions.append((fields, route, kernel))

    schedule = order_channels(pipe.channels(), tuple(handshakes), queue_depth=pipe.queue_depth)
    result: dict[int, Command] = {}
    for event in schedule.events:
        if event.phase != "retire":
            continue
        i = event.packet
        before = 0
        for parent in schedule.parents[i]:
            before |= (1 << parent) | result[parent].ancestors
        fields, route, kernel = actions[i]
        result[i] = Command(packets[i], fields, route, schedule.parents[i], before, kernel)
    if result[len(packets) - 1].ancestors != (1 << (len(packets) - 1)) - 1:
        raise ValueError("completion can precede outstanding commands")
    return result


@dataclass(frozen=True)
class PacketResult:
    """Final images and touched rows from a bounded functional replay."""

    external: dict[str, bytes]
    local: dict[tuple[str, int], bytes]
    commands: dict[int, Command]


class _Storage:
    """Protect each local row across all legal interleavings, including overwrites."""

    def __init__(self, design: Design, dma: TileDMA) -> None:
        self.order: Literal["<", ">"] = "<" if dma.byteorder == "little" else ">"
        memories = design.software["memories"]
        self.width = {k: m["address_unit"]["bytes"] for k, m in memories.items()}
        self.capacity = {k: m["bytes"] // self.width[k] for k, m in memories.items()}
        self.data: dict[tuple[str, int], bytes] = {}
        self.readers: dict[tuple[str, int], int] = defaultdict(int)
        self.writers: dict[tuple[str, int], int] = defaultdict(int)
        self.remaining = 1 << 20

    def visit(self, i: int, cmd: Command, name: str, row: int, *, write: bool) -> None:
        """Check the physical port even when the arithmetic discards the result."""
        key = name, row
        self.remaining -= 1
        if self.remaining < 0 or not 0 <= row < self.capacity[name]:
            raise ValueError("local address or visit budget exceeded")
        conflicts = self.writers[key] | (self.readers[key] if write else 0)
        if conflicts & ~(cmd.ancestors | (1 << i)):
            raise ValueError(f"unordered access to {name}[{row}] by packet {i}")
        if write:
            self.writers[key], self.readers[key] = 1 << i, 0
        else:
            self.readers[key] |= 1 << i

    def access(self, i: int, cmd: Command, name: str, row: int, value: bytes | None = None) -> bytes:
        self.visit(i, cmd, name, row, write=value is not None)
        key = name, row
        if value is None:
            if key not in self.data:
                raise ValueError(f"uninitialized {name}[{row}]")
            return self.data[key]
        if len(value) != self.width[name]:
            raise ValueError("tile does not occupy exactly one local row")
        self.data[key] = value
        return value

    def transfer(self, i: int, cmd: Command, dma: TileDMA, images: dict[str, bytearray]) -> None:
        name = cmd.route.storage
        if name is None:
            raise ValueError("missing transfer storage")
        size = self.width[name]
        f = cmd.fields
        local, base = f[dma.local], f[dma.external]
        rows = 1 if cmd.route.layout == "linear" else f[dma.rows]
        cols = f[dma.columns]
        top, bottom, left, right = (f[x] if cmd.route.layout == "padded" else 0 for x in dma.padding)
        count = (rows + top + bottom) * (cols + left + right)
        if not count:
            return
        if local + count > self.capacity[name]:
            raise ValueError("oversized DMA")
        if rows and cols and name not in images:
            raise ValueError(f"missing external image for {name}")
        for y in range(-top, rows + bottom):
            for x in range(-left, cols + right):
                if not (0 <= x < cols and 0 <= y < rows):
                    self.access(i, cmd, name, local, bytes(size))
                else:
                    image = images[name]
                    start = (base + y * f[dma.stride] + x) * size
                    if start + size > len(image):
                        raise ValueError("external DMA range exceeds supplied image")
                    if cmd.route.action == "read":
                        self.access(i, cmd, name, local, bytes(image[start:start + size]))
                    else:
                        image[start:start + size] = self.access(i, cmd, name, local)
                local += 1

    def execute(self, i: int, cmd: Command, kernel: Kernel, design: Design) -> None:
        program, rule = kernel.program, kernel.writeback
        if not program or not rule:
            raise ValueError("missing stateful packet equation")
        begin, end = cmd.fields[program.begin], cmd.fields[program.end]
        if begin >= end or any(cmd.fields[axis] == 0 for axis, _ in program.loops):
            return  # a zero-trip packet still participates in every handshake
        size = self.width[program.memory]
        if end > self.capacity[program.memory] or size * 8 != program.table.width:
            raise ValueError("invalid microcode range or word size")
        table = bytes(begin * size) + b"".join(self.access(i, cmd, program.memory, j) for j in range(begin, end))
        fields, rows = packet_rows(design, kernel, cmd.packet, table)
        cost = prod(axis.extent for axis in kernel.equation.axes)

        def read(slot: int, address: int) -> Array:
            tensor = kernel.equation.inputs[slot]
            raw = self.access(i, cmd, kernel.inputs[slot], address)
            dtype = np.dtype(tensor.dtype).newbyteorder(self.order)
            return np.frombuffer(raw, dtype=dtype).astype(tensor.dtype).reshape(tensor.shape)

        def discard(slot: int, address: int) -> None:
            self.visit(i, cmd, kernel.inputs[slot], address, write=False)

        for row in rows:
            self.remaining -= cost
            if self.remaining < 0:
                raise ValueError("packet arithmetic exceeds witness budget")
            state, result = tile_update(kernel, fields, row, read, discard=discard)
            for name, data in ((kernel.output, state), (rule.readout, result)):
                self.access(i, cmd, name, row[0], data.astype(data.dtype.newbyteorder(self.order)).tobytes())


def execute(design: Design, packets: tuple[bytes, ...], images: dict[str, bytes]) -> PacketResult:
    """Run a bounded witness over disjoint external images, returning the resulting images."""
    pipeline = Pipeline.read(design)
    storage = _Storage(design, pipeline.dma)
    if not isinstance(images, dict) or any(
        not isinstance(name, str) or not isinstance(blob, bytes) for name, blob in images.items()
    ):
        raise ValueError("external images must map memory names to bytes")
    external = {name: bytearray(blob) for name, blob in images.items()}
    commands = _plan(design, pipeline, packets)
    for i, cmd in commands.items():
        if cmd.kernel is not None:
            storage.execute(i, cmd, cmd.kernel, design)
        elif cmd.route.action != "complete":
            storage.transfer(i, cmd, pipeline.dma, external)
    return PacketResult({name: bytes(data) for name, data in external.items()}, storage.data, commands)


def replay(design: Design, packets: tuple[bytes, ...], images: dict[str, bytes]) -> dict[str, bytes]:
    return execute(design, packets, images).external
