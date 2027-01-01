"""Ordered, local tile updates with explicit initial state and two observable results."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from math import prod

import numpy as np

from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.kernels import Kernel
from merlin.contracts.model import Design

from .indexed import Array, check_domain, evaluate


def packet_rows(design: Design, kernel: Kernel, packet: bytes,
                image: bytes) -> tuple[dict[str, int], Iterator[tuple[int, ...]]]:
    """Decode a complete packet and enforce storage bounds before reading local tiles."""
    program = kernel.program
    if program is None or kernel.writeback is None:
        raise ValueError("missing address program")
    memories = design.software["memories"]
    if len(image) > memories[program.memory]["bytes"]:
        raise ValueError("address image exceeds local capacity")
    modes = design.isa["instructions"]
    mode, = [m for m in modes if m["id"] == kernel.instruction]
    if mode.get("availability", "available") != "available":
        raise ValueError(f"{kernel.instruction}: unavailable packet equation")
    if not isinstance(packet, bytes) or len(packet) * 8 != mode["width"]:
        raise ValueError("expected one complete packet")
    name, fields = decode(modes, int.from_bytes(packet, mode["byteorder"]))
    if name != kernel.instruction:
        raise ValueError("packet does not select the requested kernel")
    encode(modes, name, fields)
    sizes = [prod(t.shape) * np.dtype(t.dtype).itemsize for t in kernel.equation.inputs]
    limits = [memories[port]["bytes"] // size for port, size in zip(kernel.inputs, sizes, strict=True)]
    out_size = prod(kernel.equation.output.tensor.shape) * kernel.writeback.bits // 8
    bounds = [limits[program.order.index(i)] for i in range(len(limits))]
    bounds[0] = min(bounds[0], memories[kernel.writeback.readout]["bytes"] // out_size)

    def checked() -> Iterator[tuple[int, ...]]:
        for row in program.walk(fields, image):
            if any(i >= limit for i, limit in zip(row, bounds, strict=True)):
                raise ValueError("address exceeds local capacity")
            yield row

    return fields, checked()


def tile_update(kernel: Kernel, fields: dict[str, int], row: tuple[int, ...],
                read: Callable[[int, int], Array], *,
                discard: Callable[[int, int], None] | None = None) -> tuple[Array, Array]:
    """Read inputs before writeback. A discarded port still needs an address witness.

    Packet replay checks the physical row and its ordering. For a standalone
    set of tiles the supplied rows themselves describe the available storage.
    """
    rule, program = kernel.writeback, kernel.program
    if rule is None:
        raise ValueError("missing writeback contract")
    if len(row) != len(kernel.inputs) or any(type(i) is not int or i < 0 for i in row):
        raise ValueError("expected one local address per input")
    if program and not program.selected(fields):
        raise ValueError("packet does not select the requested update")
    reset = fields.get(rule.clear) if rule.clear is not None else 0
    if type(reset) is not int or reset not in (0, 1):
        raise ValueError("expected an explicit one-bit clear field")
    order = program.order if program else (*range(1, len(row)), 0)
    inputs = []
    for slot, column in enumerate(order):
        literal = program.broadcast if program else None
        if literal and program and literal.column == program.table.columns[column].name:
            scalar = literal.scalar(fields)
            if scalar is not None:
                if literal.reads_row:
                    (discard or read)(slot, row[column])
                tensor = kernel.equation.inputs[slot]
                inputs.append(np.full(tensor.shape, scalar, dtype=tensor.dtype))
                continue
        inputs.append(read(slot, row[column]))
    value = evaluate(kernel.equation, tuple(inputs))
    state = np.zeros_like(value) if reset else value
    source = value if rule.before_clear else state
    return state, source.astype(f"int{rule.bits}")


def replay_updates(kernel: Kernel, fields: Mapping[str, int], rows: Iterable[tuple[int, ...]],
                   *operands: Mapping[int, Array]) -> tuple[dict[int, Array], dict[int, Array]]:
    """Arguments follow equation order. Repeated addresses observe the latest committed tile."""
    if len(operands) != len(kernel.inputs):
        raise ValueError("expected initial tiles for every input")
    check_domain(kernel.equation)
    cost = prod(axis.extent for axis in kernel.equation.axes)
    initial: dict[tuple[str, int], Array] = {}
    for port, tiles in zip(kernel.inputs, operands, strict=True):
        for index, tile in tiles.items():
            prior = initial.setdefault((port, index), tile)
            if prior is not tile and (prior.dtype != tile.dtype or not np.array_equal(prior, tile)):
                raise ValueError("inconsistent initial tiles for the same local address")
    state: dict[int, Array] = {}
    outputs: dict[int, Array] = {}

    def read(slot: int, address: int) -> Array:
        if kernel.inputs[slot] == kernel.output and address in state:
            return state[address]
        try:
            return initial[kernel.inputs[slot], address]
        except KeyError as error:
            raise ValueError("missing local tile or initial accumulator") from error

    values = dict(fields)
    for count, row in enumerate(rows, 1):
        if count * cost > 1 << 20:
            raise ValueError("tile updates exceed CPU witness budget")
        value, output = tile_update(kernel, values, row, read)
        state[row[0]], outputs[row[0]] = value, output
    return state, outputs
