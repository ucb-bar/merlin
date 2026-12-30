"""Check the executed commands of a specialized dispatch against what its interface asks for.

The commands run on whole rows instead of numbers: every row of on-chip memory remembers which input bytes it was loaded
with, or which products it sums. What a command reads and writes comes from the design's spec, so nothing here names a
target, a memory or a field. The numbers themselves are :mod:`merlin.verification.command_stream`'s question.
"""

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import islice
from math import prod

import numpy as np

from merlin.contracts.isa.access import StridedBytes
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.numerics.elementwise import MAX_POOL, SUM
from merlin.contracts.numerics.readout import SCALED, local_i8_readout
from merlin.oot.grading import command_checks
from merlin.oot.grading.transfers import LoadDependencies, Transfers
from merlin.runtime.abi import Param
from merlin.verification.command_stream import Abstained, Machine, Refuted


@dataclass(frozen=True)
class Row:
    """Where the values in one row of on-chip memory come from. An empty one holds zeros."""

    source: tuple | None = None  # the input bytes it was loaded with: (address, bytes)
    left: frozenset = frozenset()  # the input bytes it depends on otherwise; of a product, those of its left operand
    result: bool = False
    loads: frozenset = frozenset()  # the loads of the retained operand it depends on
    added: tuple = ()  # of a sum that loads built, the input bytes of each term


class Rows(Machine):
    """Runs commands on whole rows. ``stored`` is called with each host tile a command writes, and its rows:
    of each host row, (first byte, bytes, memory row). ``constants`` admits loads that repeat one host row from
    outside the inputs, as address zero; that it holds the right constant is for the outputs to show."""

    def __init__(self, design, inputs, retained, stored, constants=False, *, padding=(), profile=False):
        super().__init__(design)
        self.buffers, self.retained, self.stored, self.constants = inputs, retained, stored, constants
        self.transfers = Transfers() if profile else None
        self.dependencies = LoadDependencies() if profile else None
        self.padding = padding
        self.held, self.used, self.counts = {}, set(), Counter()

    def lines(self, place, rows, columns, waits=True):
        """The memory rows a tile uses: (its row, its first column there, how many columns, the memory row).
        A command that uses a row waits for the loads into it; another load may not."""
        if place.transposed:
            rows, columns = columns, rows
        for r in range(rows):
            for c in range(0, columns, place.width):
                at = place.name, (place.cell(c, r) if place.transposed else place.cell(r, c))[0]
                if waits:
                    self.landing.pop(at, None)
                    if self.dependencies:
                        self.dependencies.wait(at)
                yield r, c, min(columns - c, place.width), at

    def move(self, op, sources, into):
        (source,) = sources
        if 0 in (source.rows, source.columns, into.rows, into.columns):
            raise Refuted("moves no rows or columns")
        rows, columns = into.rows or source.rows, into.columns or source.columns
        have = min(rows, source.rows or rows), min(columns, source.columns or columns)
        if not into.store:
            size, pitch = self.host_row("store", into, source.format, rows, columns)
            found = defaultdict(list)
            for r, c, n, at in self.lines(source, *have):
                found[r].append((c * size, n * size, self.held.get(at)))
            if have != (rows, columns) or any(row is None or not row.result for line in found.values() for *_, row in line):
                raise Refuted("stores rows without a computed result")
            self.counts["stores"] += 1
            tile = StridedBytes(into.at, rows, pitch, columns * size)
            self.stored(tile, found)
            if self.transfers:
                self.transfers.write(tile)
        elif not source.store:
            size, pitch = self.host_row("load", source, into.format, rows, columns)
            self.counts["loads"] += 1
            loads = frozenset()
            if not source.null:
                tile = StridedBytes(source.at, rows, pitch, columns * size)
                ports = [i for i, (start, end) in enumerate(self.buffers) if tile.within(start, end)]
                if not ports and any(tile.within(*span) for span in self.padding):
                    self.counts["padding_loads"] += 1
                elif not ports and (pitch or not self.constants):
                    overlap = any(tile.bounds[0] < end and start < tile.bounds[1] for start, end in self.buffers)
                    reason = ("load spans a buffer boundary" if overlap else
                              "load has no input overlap. A materialized host copy cannot prove a direct input load")
                    raise Refuted(f"reads outside the admitted input buffers ({reason})")
                if self.transfers:
                    self.transfers.read(ports, tile)
                if self.retained in ports:
                    self.counts["retained_loads"] += 1
                    loads = frozenset([self.counts["loads"]])
            elif self.transfers:
                self.transfers.zero(rows * columns * size)
            for r, c, n, at in self.lines(into, rows, columns, waits="load" not in self.unordered):
                address = source.at + r * pitch + c * size if source.null or ports else 0
                row = Row() if source.null else Row((address, n * size), loads=loads)
                if "load" in self.unordered:
                    value = "added" if into.accumulate else row.source
                    self.land(*at, 0, value)
                    if self.dependencies:
                        self.dependencies.load(at, value)
                if into.accumulate and (old := self.held.get(at)):
                    terms = [term for each in (old, row) for term in (each.added or (each.source,)) if term]
                    row = replace(self.combine([old, row]), result=True, added=tuple(terms))
                self.held[at] = row if not into.accumulate or old else None
        else:
            found = defaultdict(list)
            for r, c, n, at in self.lines(source, *have):
                found[r].append((c, n, self.held.get(at)))
            if source.transposed != into.transposed:
                found = dict.fromkeys(range(max(rows, columns)), [(0, max(rows, columns), self.combine(
                    row for line in found.values() for *_, row in line))])
            for r, c, n, at in self.lines(into, rows, columns):
                same = [(at, m, row) for at, m, row in found.get(r, ()) if at < c + n and c < at + m]
                self.held[at] = same[0][2] if [part[:2] for part in same] == [(c, n)] else self.combine(row for *_, row in same)

    def pool(self, op, sources, into):
        image, *_, windows = sources
        size, pitch = self.host_row("store", into, image.format, 1, image.columns)
        width, held = image.columns * size, [self.held.get(at) for *_, at in self.lines(image, image.rows, image.columns)]
        self.counts["stores"] += 1
        size_written = 0
        for r, window in windows.materialized():
            size_written += width
            self.stored(StridedBytes(into.at + r * pitch, 1, pitch, width), {0: [(0, width, [held[pixel] for pixel in window])]})

        if size_written and self.transfers:
            self.transfers.write(StridedBytes(into.at, 1, pitch, size_written))

    def matmul(self, op, sources, into):
        lhs, rhs = sources
        if 0 in (into.rows, into.columns):
            raise Refuted("computes no rows or columns")
        rows, depth = min(n for n in (lhs.rows, into.rows) if n is not None), lhs.columns
        left, loads = defaultdict(set), set()
        for place, shape in (lhs, (rows, depth)), (rhs, (depth, into.columns)):
            for r, _, n, at in self.lines(place, *shape):
                row = self.held.get(at) or Row()
                loads |= row.loads
                read = row.left
                if row.source:
                    address, nbytes = row.source
                    read = {(address, min(nbytes, n * self.bits[place.format] // 8))}
                self.used |= read
                if place is lhs:
                    left[None if lhs.transposed else r] |= read
        self.counts["computes"] += 1
        for r, _, _, at in self.lines(into, into.rows, into.columns):
            old = self.held.get(at) if into.accumulate else Row()
            if old is None or r >= rows and not into.accumulate:  # sums that start from nothing, or that no product reaches
                self.held[at] = None
            else:
                start = {old.source} - {None}
                self.held[at] = Row(None, old.left | left[r] | left[None] | start, True, old.loads | loads)

    def rescale(self, op, sources, into):
        self.move(op, sources[:1], into)

    def combine(self, rows):
        rows = [row or Row() for row in rows]
        return Row(None, frozenset().union(*(row.left for row in rows), *({row.source} - {None} for row in rows)),
                   any(row.result for row in rows), frozenset().union(*(row.loads for row in rows)))

    def elementwise(self, op, sources, into):
        shape = self.extent(sources, into)
        found = self.combine(self.held.get(at) for place in sources if getattr(place, "store", None)
                             for *_, at in self.lines(place, *shape))
        for *_, at in self.lines(into, *shape):
            self.held[at] = Row(None, found.left, True, found.loads)

    undescribed = elementwise


def _binding(design, mapping, readout):
    """How the spec says this readout is asked for; nothing when the design has only one way to read results."""
    bindings = design.software.get("readout_bindings", {}).get(mapping, {})
    if not bindings and readout["scale"] is None:
        return {}
    for name, binding in bindings.items():
        if design.numerics["readouts"][name]["steps"] == (SCALED if readout["scale"] is not None else []):
            return binding
    raise ValueError("the requested readout has no ISA binding")


def _sum_contract(design, name, *, relu):
    """A sum or a pool as a product's readout: the memory that holds it narrows it without a gain."""
    storage = design.software["elementwise_mappings"][name]["storage"]
    mapping = local_i8_readout(design, storage, relu=relu)
    return {"mapping": mapping, "window": None, "retained_port": None, "readouts": [{"scale": 1.0, "relu": relu}]}


def _window(geometry):
    from merlin.compiler.semantic.convolution import Window2D

    return Window2D(**{key: tuple(value) for key, value in geometry.items()})


def _check_operands(work, inputs, begin, nbytes, rows):
    """The memory ``rows`` that a store reads hold the operands of ``nbytes`` output bytes from ``begin`` on."""
    if work["operation"] == SUM:  # its inputs are laid out like its output; zero stands for a constant
        wanted = [[0] * bool(work["offset"]) + [start + begin for start, _ in inputs]]
    else:
        window, ((start, _),) = _window(work["window"]), inputs
        batch, height, width, channels = window.input_shape
        at, lane = divmod(begin, channels)
        if lane + nbytes > channels:
            raise Refuted("pools across the end of an output pixel")
        image, row, column = np.unravel_index(at, (batch, *window.output_spatial))
        pixels = [(int(row) * window.stride[0] + i - window.padding[0], int(column) * window.stride[1] + j - window.padding[1])
                  for i in range(window.kernel[0]) for j in range(window.kernel[1])]
        wanted = [[start + ((int(image) * height + y) * width + x) * channels + lane if 0 <= y < height and 0 <= x < width else 0]
                  for y, x in pixels]
    terms = [row.added or (row.source or (None, 0),) if row else () for row in rows]
    if (sorted(map(sorted, wanted)) != sorted(sorted(address for address, _ in row if address is not None) for row in terms)
            or any(size < nbytes for row in terms for _, size in row)):
        raise Refuted("stores from a row that does not hold its operands")


def _window_coverage(geometry, shape):
    """Mark source elements that contribute to at least one output window."""
    window = _window(geometry)
    if tuple(shape) != window.input_shape:
        raise ValueError("direct-window evidence requires the image call buffer in NHWC order")
    _, height, width, _ = shape
    axes = []
    for size, outputs, kernel, stride, dilation, pad in zip(
        (height, width), window.output_spatial, window.kernel, window.stride, window.dilation, window.padding[:2],
        strict=True,
    ):
        coordinates = {out * stride + tap * dilation - pad for out in range(outputs) for tap in range(kernel)}
        axes.append(np.isin(np.arange(size), list(coordinates)))
    y, x = axes
    return np.broadcast_to(y[None, :, None, None] & x[None, None, :, None], shape).ravel()


def issued(design, events):
    """Decode retired operands in bounded batches, preserving positions across fences."""
    offset = 0
    records = ({"op": "fence", "pc": pc} if word is None else
               {"op": "rocc", "pc": pc, "insn": word, "rs1": rs1, "rs2": rs2}
               for pc, word, rs1, rs2 in events)
    while batch := list(islice(records, 2048)):
        for at, command, fields in command_checks.stream(design, batch):
            yield offset + at, command, fields
        offset += len(batch)


def verify(design, row, contract, arguments, events, *, padding=()):
    """Check the traced commands of one call: ``(pc, word, rs1, rs2)`` each, with no word for a fence."""
    try:
        return check(design, row, contract, arguments, issued(design, events), padding=padding, profile=True)
    except (Refuted, Abstained) as error:
        raise ValueError(str(error)) from error


def check(design, row, contract, arguments, stream, *, padding=(), profile=False):
    """Check all transfers, readout modes, products and completion within one call."""
    if "moves" in contract:
        raise ValueError("move device execution requires a qualified storage and completion verifier")
    if "region" in contract:
        raise ValueError("region device execution requires a qualified storage and completion verifier")
    work = contract.get("elementwise")
    if work:
        if work["operation"] not in (SUM, MAX_POOL):
            raise ValueError("elementwise device execution requires a qualified storage and completion verifier")
        contract = _sum_contract(design, contract["mapping"], relu=work["operation"] == SUM and work["relu"])
    inputs, outputs, readouts = row["inputs"], row["outputs"], contract["readouts"]
    buffers = [Param("", port["element"], tuple(port["shape"])) for port in (*inputs, *outputs)]
    ranges = [(address, address + port.nbytes) for address, port in zip(arguments, buffers, strict=True)]
    if any(lo <= 0 or hi <= lo for lo, hi in ranges):
        raise ValueError("specialized dispatch has a null or empty ABI buffer")
    # Native dispatch outputs are fresh. Reads can share storage, except for
    # recurrences whose carried input and staging allocation must be disjoint.
    first_checked = 1 if "owned_carry" in contract else len(inputs)
    for index in range(first_checked, len(ranges)):
        start, end = ranges[index]
        if any(start < other_end and other_start < end for other_start, other_end in ranges[:index]):
            if "owned_carry" in contract:
                raise ValueError("recurrence requires disjoint input and output staging buffers")
            raise ValueError("specialized dispatch output overlaps another ABI buffer")
    if len(readouts) != len(outputs):
        raise ValueError("command checking requires one readout per output")
    bindings = [_binding(design, contract["mapping"], readout) for readout in readouts]
    covered = [np.zeros(port.nbytes, dtype=bool) for port in buffers[len(inputs):]]
    result_lhs, reused = contract.get("result_lhs_ports"), defaultdict(set)

    def stored(tile, rows):
        output = next((i for i, (start, end) in enumerate(ranges[len(inputs):]) if start <= tile.address < end), None)
        if output is None:
            raise Refuted("does not store to an admitted output")
        start, shape = ranges[len(inputs) + output][0], outputs[output]["shape"]
        if not tile.within(*ranges[len(inputs) + output]):
            raise Refuted("stores outside its output buffer")
        element = len(covered[output]) // prod(shape)
        _check_readout(machine, command, fields, bindings[output], readouts[output],
                       (tile.address - start) // element % shape[-1], max(1, tile.width // element))
        pitch = len(covered[output]) // shape[0]
        for r, (begin, end) in enumerate(tile.intervals()):
            covered[output][begin - start:end - start] = True
            for at, nbytes, held in rows[r]:
                if work:
                    _check_operands(work, ranges[:len(inputs)], begin - start + at, nbytes, held if type(held) is list else [held])
                    continue
                for load in held.loads:
                    reused[load].add(output)
                if result_lhs is not None:
                    port = result_lhs[output]
                    width = buffers[port].nbytes // buffers[port].shape[0]
                    line = ranges[port][0] + (begin - start) // pitch * width
                    if (end - 1 - start) // pitch != (begin - start) // pitch or not held.left or any(
                            not line <= address <= address + nbytes <= line + width for address, nbytes in held.left):
                        raise Refuted("stores a raw projection from the wrong input row")

    if any(a < end and start < b for a, b in padding for start, end in ranges[len(inputs):]):
        raise ValueError("device outputs overlap read-only padding storage")
    if not contract["window"] or not any(contract["window"]["padding"]):
        padding = ()
    machine = Rows(design, ranges[:len(inputs)], contract["retained_port"], stored,
                   bool(work and (work["operation"] == MAX_POOL or work["offset"])), padding=padding, profile=profile)
    disallowed, pending = forbidden(design), False
    for at, command, fields in stream:
        if command is not None and command.partition(".")[0] in disallowed:
            raise ValueError(f"illegal instruction {command} at event {at}")
        machine.counts["fences"] += command is None
        if command is None and machine.dependencies:
            machine.dependencies.barriers += 1
        pending = command is not None
        machine.issue(at, command, fields)
    if not (work or machine.counts["computes"]) or pending:
        raise ValueError("specialized device call needs compute and a completion fence")
    if any(not each.all() for each in covered):
        raise ValueError("device stores do not cover all live dispatch outputs")
    if contract["window"]:
        (start, end), seen = ranges[0], np.zeros(buffers[0].nbytes, dtype=bool)
        for address, nbytes in machine.used:
            if start <= address < end:
                seen[address - start:address - start + nbytes] = True
        if not seen[_window_coverage(contract["window"], inputs[0]["shape"])].all():
            raise ValueError("direct convolution did not consume the contributing bytes of the original image")
    if contract["retained_port"] is not None:
        machine.counts["reused_weight_loads"] = sum(len(served) > 1 for served in reused.values())
        if not machine.counts["reused_weight_loads"]:
            raise ValueError("no retained weight load served several results")
    counts = dict(machine.counts)
    if profile:
        counts["transfers"] = machine.transfers.summary()
        counts["synchronization"] = machine.dependencies.summary()
    return counts


def _check_readout(machine, command, fields, binding, readout, first_column, columns):
    """A store reads results in the way the interface asks for: width, gain and activation."""
    if control := binding.get("control"):
        name, form, _, field, value = control
        if command != f"{name}.{form}" or fields[field] != value:
            raise Refuted("uses the wrong result readout width")
    if gain := binding.get("scale"):
        scale = readout["scale"]
        if isinstance(scale, dict):
            # A store applies one coefficient, so all its columns must belong to one group.
            group, last = first_column // scale["columns"], (first_column + columns - 1) // scale["columns"]
            if group != last:
                raise Refuted("stores columns with different gains")
            scale = scale["values"][group]
        if machine.setting(gain) != struct.unpack("<I", struct.pack("<f", scale))[0]:
            raise Refuted("uses the wrong readout gain")
        activation = binding.get("relu_after_narrow")
        if activation is not None and machine.setting(activation) != (activation[-1] if readout["relu"] else 0):
            raise Refuted("uses the wrong readout activation")
