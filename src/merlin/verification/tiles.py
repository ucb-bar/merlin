"""Replay decoded register-to-tile events. There is no clock, allocator or implicit initializer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from merlin.contracts.hardware.lanes import VectorMode
from merlin.contracts.hardware.tiles import (
    GroupRead,
    GroupWrite,
    TileGeometry,
    TileIssue,
)

from .vector_registers import LengthUpdate, VectorFile

Row = tuple[int, ...]
Tile = dict[int, Row]


@dataclass(frozen=True)
class TileAccess:
    command: str
    slot: int
    rows: range
    sources: tuple[int, ...] = ()
    destination: tuple[int, ...] = ()
    reads_previous: bool = False
    groups: tuple[GroupRead, ...] = ()
    writes: tuple[GroupWrite, ...] = ()


def _signed(value: int, bits: int) -> int:
    high = 1 << (bits - 1)
    return (value ^ high) - high


class VectorIssueError(ValueError):
    """A live configuration prevented the enclosing vector machine from issuing a tile command."""

    def __init__(self, command: str, reason: Literal["disabled", "illegal", "restart", "mode"]):
        self.reason = reason
        super().__init__(f"{command}: vector issue refused ({reason})")


class TileTrace:
    """Signed wraparound accumulation in the defined, initialized region of each slot.

    The vector register file can be shared with a vector replay. A missing panel
    element, control transition or accumulator row invalidates a witness.
    """

    def __init__(self, geometry: TileGeometry, vectors: VectorFile | None = None):
        self.geometry = geometry
        self.unit = geometry.unit
        mode = geometry.vector
        if geometry.edge > 256 or self.unit.depth > 64:
            raise ValueError("tile exceeds replay budget")
        if not 8 <= self.unit.operand_bits <= self.unit.accumulator_bits <= 64 or self.unit.operand_bits % 8:
            raise ValueError("expected byte-addressable tile operands of at most 64 bits")
        # A standalone trace consumes already-issued operations. A shared file also checks dispatch.
        if vectors is not None and self.unit.issue != TileIssue.DECODED and vectors.state is None:
            raise ValueError("a shared register file requires live vector state")
        self.vectors = vectors or VectorFile(mode.engine, mode.register_bits)
        if self.vectors.engine != mode.engine or self.vectors.register_bits != mode.register_bits:
            raise ValueError("incompatible vector file for tile replay")
        self.inputs = mode.engine.mode(register_bits=mode.register_bits, element_bits=self.unit.operand_bits)
        self.output = mode.engine.mode(register_bits=mode.register_bits, element_bits=self.unit.accumulator_bits,
                                       group=self.unit.widen)
        self._tiles: dict[int, Tile] = {}
        self._mode: VectorMode | None = None
        self._setting: LengthUpdate | None = None
        self._signed_setup = False
        self.rows = self.columns = self.depth = 0
        self.events: list[TileAccess] = []

    def configure(self, mode: VectorMode, *, rows: int, columns: int, depth: int, writes: int = 1) -> None:
        """Supply the observed transfer or operand mode. Extents are the effective values after setup."""
        if mode not in (self.inputs, self.output):
            raise ValueError("expected the operand or accumulator register group")
        if type(writes) is not int or writes < 1:
            raise ValueError("expected at least one setup write")
        if (control := self.unit.control) and self._mode != mode and writes < control.writes_on_width_change:
            raise ValueError("incomplete tile precision transition")
        self.geometry.check_extents(rows, columns, depth, allow_empty=self.unit.issue == TileIssue.VECTOR_COLUMNS)
        self._setting = None
        self._signed_setup = False
        self._mode = mode
        self.rows, self.columns, self.depth = rows, columns, depth

    def _live(self, command: str) -> LengthUpdate | None:
        state = self.vectors.state
        if state is None or self.unit.issue == TileIssue.DECODED:
            return None
        if state.enabled is not True:
            raise VectorIssueError(command, "disabled")
        if not state.setting or not state.setting.mode:
            raise VectorIssueError(command, "illegal")
        if type(state.start) is not int or state.start != 0:
            raise VectorIssueError(command, "restart")
        return state.setting

    def _select(self, command: str | None, slot: int, mode: VectorMode) -> str | None:
        if command is None:
            raise ValueError("operation unavailable on this tile interface")
        if type(slot) is not int or slot not in self.unit.slots:
            raise ValueError("unsupported accumulator slot")
        if setting := self._live(command):
            # Even a vector setter that preserves VL and SEW clears the tile configuration.
            if self.unit.issue == TileIssue.VECTOR_COLUMNS and setting is not self._setting:
                raise VectorIssueError(command, "mode")
            if self.unit.issue == TileIssue.NONEMPTY_VECTOR and not setting.length:
                return None
            if setting.mode != mode:
                raise VectorIssueError(command, "mode")
        if self._mode != mode:
            raise ValueError(f"{command}: wrong precision or register grouping")
        if not self.columns or (command in (self.unit.update, self.unit.zero) and not self.rows):
            return None
        if command == self.unit.update and not self.depth:
            return None
        return command

    def _read(self, base: int, mode: VectorMode, count: int) -> Row:
        values = []
        for v in self.vectors.read(base, mode)[:count]:
            if v is None:
                raise ValueError(f"uninitialized source vector group at {base}")
            values.append(_signed(v, mode.element_bits))
        return tuple(values)

    def _row(self, slot: int, row: int) -> Row:
        if type(row) is not int or not 0 <= row < self.rows:
            raise ValueError("row outside configured tile")
        stored = self._tiles.get(slot, {}).get(row)
        if stored is None or len(stored) < self.columns:
            raise ValueError(f"missing accumulator row {row} in slot {slot} at the selected width")
        return stored[:self.columns]

    def _write(self, slot: int, rows: Tile) -> None:
        """Written columns form a prefix. Preserve every previously defined cell outside it."""
        tile = self._tiles.setdefault(slot, {})
        for row, values in rows.items():
            tile[row] = values + tile.get(row, ())[len(values):]

    def configure_words(self, events: tuple[tuple[int, Mapping[int, int]], ...]) -> None:
        """Bind one complete, ordered transition from the scalar values at each issue.

        Precision writes clear the row and depth settings. The readout mode uses
        an explicit row selector and only the column extent. Do not reuse a
        previous successful setup after a malformed sequence.
        """
        enc, control = self.unit.encoding, self.unit.control
        if enc is None or enc.setup is None or control is None:
            raise ValueError("expected encoded tile configuration")
        setup = enc.setup
        self._mode, self._signed_setup = None, False
        state = self.vectors.state if self.unit.issue == TileIssue.VECTOR_COLUMNS else None
        if state and state.enabled is not True:
            raise VectorIssueError(control.precision, "disabled")
        writes = control.writes_on_width_change
        if len(events) < writes + 1:
            raise ValueError("incomplete precision transition")

        def scalar(registers: Mapping[int, int], index: int) -> int:
            value = registers.get(index) if index else 0
            if type(value) is not int or value < 0 or (state and state.xlen and value >= 1 << state.xlen):
                raise ValueError("missing scalar setup operand")
            return value

        modes = set()
        results = []
        for word, registers in events[:writes]:
            args = setup.precision.decode(word)
            results.append((args["result"], 0))
            modes.add((scalar(registers, args["mode"]), scalar(registers, args["format"])))
        if modes not in ({setup.signed}, {setup.readout}):
            raise ValueError("inconsistent or unsupported precision writes")
        signed = setup.signed in modes
        edge = self.geometry.edge
        sizes = [edge, edge, 1]
        required = (setup.columns, setup.rows, setup.depth) if signed else (setup.columns,)
        if len(events) != writes + len(required):
            raise ValueError("incomplete or extra extent settings")
        for i, (form, (word, registers)) in enumerate(zip(required, events[writes:], strict=True)):
            args = form.decode(word)
            request = scalar(registers, args["request"])
            sizes[i] = min(request, self.unit.depth if i == 2 else edge)
            results.append((args["result"], sizes[i]))
        mode = self.inputs if signed else self.output
        self.configure(mode, columns=sizes[0], rows=sizes[1], depth=sizes[2], writes=writes)
        self._signed_setup = signed
        if state:
            layout = mode.engine.control
            assert layout is not None
            _, fmt = setup.signed if signed else setup.readout
            raw = fmt | layout.encode(mode.element_bits, mode.group, tails=True, masked=True)
            column_rd = results[writes][0] or None
            self._setting = LengthUpdate(control.columns, column_rd, mode, raw, self.columns,
                                         range(self.columns, self.columns + 1), True, True)
            state.configure(self._setting)
            # A later row or depth setter may overwrite the column destination.
            state.scalars.update((rd, value) for rd, value in results if rd)

    def issue(self, word: int, scalars: Mapping[int, int]) -> Row | None:
        """Execute a canonical data-path word after independent setup.

        An encoding that shares a signed update with a different arithmetic
        mode needs evidence of the signed mode at the issue site.
        """
        enc = self.unit.encoding
        if not enc or type(word) is not int or not 0 <= word < 2**32:
            raise ValueError("expected a word and a tile encoding")
        for form in (enc.update, enc.zero, enc.broadcast, enc.read_row, enc.write_row, enc.discard):
            if form is None or word & form.mask != form.base:
                continue
            args = form.decode(word)
            if form is enc.update:
                if enc.setup and not self._signed_setup:
                    raise ValueError("missing signed tile mode")
                self.update(args["slot"], args["lhs"], args["rhs"])
            elif form is enc.zero:
                self.zero(args["slot"])
            elif form is enc.broadcast:
                self.load(args["slot"], args["vector"])
            elif form is enc.discard:
                self.discard()
            else:
                index = args["index"]
                raw = scalars.get(index) if index else 0
                if type(raw) is not int or not 0 <= raw < 2**32:
                    raise ValueError("missing or invalid scalar row selector")
                if selector := enc.selector_slot:
                    slot = raw >> selector.offset & ((1 << selector.bit_width) - 1)
                    row = raw & ((1 << selector.offset) - 1)
                    if enc.selector(slot, row) != raw:
                        raise ValueError("noncanonical scalar row selector")
                else:
                    slot, row = args["slot"], raw
                if form is enc.read_row:
                    return self.read(slot, row, args["vector"])
                self.load(slot, args["vector"], row=row)
            return None
        raise ValueError("unknown tile word")

    def zero(self, slot: int) -> None:
        name = self._select(self.unit.zero, slot, self.inputs)
        if name is None:
            return
        self._write(slot, dict.fromkeys(range(self.rows), (0,) * self.columns))
        self.events.append(TileAccess(name, slot, range(self.rows)))

    def load(self, slot: int, base: int, *, row: int | None = None) -> None:
        """A missing row selects the explicit broadcast command."""
        name = self._select(self.unit.broadcast if row is None else self.unit.write_row, slot, self.output)
        source = tuple(self.output.registers(base))
        if name is None:
            return
        if row is not None and (type(row) is not int or not 0 <= row < self.rows):
            raise ValueError("row outside configured tile")
        rows = range(self.rows) if row is None else range(row, row + 1)
        values = self._read(base, self.output, self.columns)
        self._write(slot, dict.fromkeys(rows, values))
        self.events.append(TileAccess(name, slot, rows, sources=source))

    def update(self, slot: int, lhs: int, rhs: int) -> None:
        name = self._select(self.unit.update, slot, self.inputs)
        # Empty panels suppress reads and writes. Operand encodings still have to be legal.
        left = self.geometry.operands(lhs, self.depth)
        right = self.geometry.operands(rhs, self.depth)
        if name is None:
            return
        a = [self._read(reg, self.inputs, self.rows) for reg in left]
        b = [self._read(reg, self.inputs, self.columns) for reg in right]
        bits = self.unit.accumulator_bits
        mask = (1 << bits) - 1
        # Validate every old row before committing any part of this update.
        after: Tile = {}
        for i in range(self.rows):
            old = self._row(slot, i)
            after[i] = tuple(
                _signed((seed + sum(a[k][i] * b[k][j] for k in range(self.depth))) & mask, bits)
                for j, seed in enumerate(old)
            )
        self._write(slot, after)
        groups = self.geometry.read_windows(lhs, rhs) if self.unit.panel_reads else ()
        self.events.append(TileAccess(name, slot, range(self.rows), sources=left + right, reads_previous=True,
                                      groups=groups))

    def read(self, slot: int, row: int, base: int) -> Row | None:
        name = self._select(self.unit.read_row, slot, self.output)
        destination = tuple(self.geometry.row_group(base))
        if name is None:
            return None
        values = self._row(slot, row)
        mask = (1 << self.unit.accumulator_bits) - 1
        raw = [v & mask for v in values]
        # A clamped readout makes no promises about lanes beyond the configured columns.
        self.vectors.write(base, self.output, [*raw, *([None] * (self.geometry.edge - self.columns))])
        writes = self.geometry.write_groups(base, row, self.columns) if self.unit.row_writes else ()
        self.events.append(TileAccess(name, slot, range(row, row + 1), destination=destination,
                                      reads_previous=True, writes=writes))
        return values

    def discard(self) -> None:
        if not self.unit.discard:
            raise ValueError("no discard command")
        self._live(self.unit.discard)
        self._tiles.clear()
        self._mode = None
