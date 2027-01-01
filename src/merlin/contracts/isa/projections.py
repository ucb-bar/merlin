"""Recover physical interfaces common to every described numerical case."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from typing import Literal, TypeVar

from ..formulas import Formula, all_of, any_of, ceil_div, negate
from ..views import Record
from .effect_expression import Expr
from .effects import footprint
from .equations import Address, Bytes, Rows, Transfer
from .operands import InstructionCase, Value, record
from .rocc import Form, Instruction, InstructionCatalog
from .rocc_binding import Fields

T = TypeVar("T")


def consistent(values: Iterable[T], description: str) -> T:
    items = list(values)
    if not items or any(item != items[0] for item in items[1:]):
        raise ValueError(f"missing or inconsistent {description}")
    return items[0]


def direct_field(value: object) -> str:
    match value.node if isinstance(value, Value) else value:
        case ["this", str(name)] if name.isidentifier():
            return name
    raise ValueError(f"expected a direct field, got {value}")


def load_context(variants: tuple[InstructionCase, ...]) -> tuple[str, int, str]:
    """Only a host read's pitch selects the stream. Other retained operands may use different banks."""
    contexts: set[tuple[str, int, str]] = set()
    for case in variants:
        (source,) = (x for x in case.result.tiles if x.memory == "host")
        match source.stride.node if isinstance(source.stride, Value) else None:
            case ["last", str(form), int(slot), str(field)] if type(slot) is int and slot >= 0:
                contexts.add((form, slot, field))
            case _:
                raise ValueError("expected the shared host pitch in a load context")
    if len(contexts) != 1:
        raise ValueError("expected a single load context")
    return contexts.pop()


@dataclass(frozen=True)
class LoadPort:
    """The configuration sampled by a host read, shared by direct and sequenced transfers."""

    command: str
    setting: str
    form: Form
    bank: int
    pitch: Formula
    fields: Fields

    def flag(self, name: str) -> Formula:
        """A width or mode selector belongs to the same retained bank as the pitch."""
        field = self.fields[name]
        if not field.is_predicate or field.origin is None or field.origin.encoding.step != 1:
            raise ValueError(f"{self.command}: expected a one-bit control for {name}")
        return field

    @classmethod
    def banks(
        cls, isa: InstructionCatalog, command: str, *, shared_pitch: tuple[Form, str] | None = None,
    ) -> tuple[LoadPort, ...]:
        """Resolve one load or its entire family in configuration bank order."""
        load = isa[isa.aliases.get(command, command)]
        name, _, field = load_context(load.active_form.cases)
        settings = [(op, f) for op in isa.instructions for f in op.available.values() if f.name == name and f.bank]
        if len(settings) != 1:
            raise ValueError(f"expected one active banked setting for {command}")
        (config, form), = settings
        if shared_pitch is not None and (form is not shared_pitch[0] or field != shared_pitch[1]):
            raise ValueError("expected the shared host pitch in a load context")
        selector = form.bank
        group = isa.banked.get(load.name)
        if group is not None and not any(op is load for op in group):
            raise ValueError(f"{command}: missing from the declared load banks")
        ports = []
        for index, op in enumerate(group or (load,)):
            mode, slot, pitch = load_context(op.active_form.cases)
            if not selector or not form.registers[selector].accepts(slot, xlen=config.form.xlen):
                raise ValueError("invalid load context index")
            if group and (slot != index or isa[op.name] is not op or isa.banked.get(op.name) is not group):
                raise ValueError(f"{op.name}: expected the declared load bank")
            if (mode, pitch) != (name, field):
                raise ValueError("load variants need the same encoded pitch field")
            move, update = isa.issued(op.name, config.name)
            setting = f"{update}.{name}"
            fields = Fields(form.registers, scope=f"{setting}.{selector}{slot}")
            ports.append(cls(move, setting, form, slot, fields[field], fields))
        return tuple(ports)


def cases(instructions: list[Record], command: str) -> list[Record]:
    """Resolve a single available payload in an exported instruction stream."""
    op, = (op for op in instructions if op["id"] == command)
    form, = op.get("payloads") or [op]
    if form.get("availability") in ("reserved", "disabled") or not form.get("cases"):
        raise ValueError(f"{command}: no available equations")
    rules: list[Record] = form["cases"]
    return rules


@dataclass(frozen=True)
class RowDMA:
    """Geometry of one rectangular host/local transfer shared by all its guarded cases."""

    direction: Literal["load", "store"]
    address: Formula
    row: Formula
    rows: Formula
    columns: Formula
    pitch: Formula

    @classmethod
    def derive(cls, instruction: Instruction, *, direction: Literal["load", "store"], memory: str,
               setting: tuple[str, ...] | tuple[str, int], port: Fields) -> RowDMA:
        if direction not in ("load", "store"):
            raise ValueError("invalid transfer direction")
        geometry = []
        for case in instruction.active_form.cases:
            result = case.result
            if result.op not in ("move", "rescale"):
                raise ValueError("expected a move or conversion")
            src, = result.tiles
            dst = result.destination
            host, local = (src, dst) if direction == "load" else (dst, src)
            if (host.memory != "host" or local.memory != memory or any(
                    t.transposed is not False or t.through is not None or t.accumulate is not False for t in (src, dst))
                    or local.stride is not None or host.rows is not None or host.columns is not None):
                raise ValueError("expected a direct rectangular transfer")
            pitch = host.stride.node if isinstance(host.stride, Value) else None
            if not pitch or pitch[:-1] != ["last", *setting] or not isinstance(pitch[-1], str):
                raise ValueError("host pitch reads a different setting")
            geometry.append((direct_field(host.at), direct_field(local.at), direct_field(local.rows), direct_field(local.columns), pitch[-1]))
        address, row, rows, columns, field = consistent(geometry, "transfer geometry")
        cmd = Fields(instruction.active_form.registers)
        return cls(direction, cmd[address], cmd[row], cmd[rows], cmd[columns], port[field])

    def local(self, memory: str, *, requires: Formula, copy_fields: tuple[Formula, ...] = ()) -> Record:
        tile = {"memory": memory, "row": self.row, "rows": self.rows, "columns": self.columns}
        effect: Record = {"requires": requires, "writes" if self.direction == "load" else "reads": [tile]}
        if copy_fields:
            effect["copy_fields"] = [self.pitch, *copy_fields]
        return effect

    def host(self, name: str, element: Bytes) -> Transfer:
        return Transfer(name, Address(self.address), Bytes(self.columns * element.value),
                        Rows(self.rows), Bytes(self.pitch))


@dataclass(frozen=True)
class BlockOutputs:
    """Two dependent results share one input, a common block size and physical size constraints."""

    src: Formula
    dst: Formula
    scales: Formula
    rows: Formula
    columns: Formula
    elements: int
    multiple: int
    limit: int
    variants: tuple[InstructionCase, ...] = ()
    scale_addresses: range | None = None
    source_format: str | None = None

    @classmethod
    def from_command(cls, instruction: Instruction, *, elements: int) -> BlockOutputs:
        """Check both results on every path and the selector widths in the issuing word."""
        form = instruction.active_form
        for selector in {direct_field(expr) for case in form.cases for expr, _ in case.conditions}:
            field = form.registers[selector]
            if field.width != 1 or field.step != 1:
                raise ValueError(f"{instruction.name} needs one Boolean field for {selector}")
        signatures = []
        for case in form.cases:
            codes, scales = case.writes
            if (not case.parallel or (codes.op, scales.op) != ("block_codes", "block_scales")
                    or len(codes.reads) != 1 or record(codes.reads) != record(scales.reads)):
                raise ValueError("expected codes and scales of the same input")
            src, = codes.tiles
            dst, host = codes.destination, scales.destination
            block = case.block_layout
            m, n = block["rows"], block["columns"]
            if (src.memory != dst.memory or host.memory != "host" or block["order"] != "block_major"
                    or direct_field(host.stride) != direct_field(m) or direct_field(host.columns) != direct_field(m)
                    or record(host.rows) != ["//", record(n), block["elements"]]):
                raise ValueError("unsupported block output layout")
            signatures.append((direct_field(src.at), direct_field(dst.at), direct_field(host.at), direct_field(m), direct_field(n),
                               block["elements"], block["multiple"], block["limit"], src.format))
        layout = consistent(signatures, "block output geometry")
        src_name, dst_name, base, rows, cols, size, multiple, limit, source_format = layout
        if any(type(n) is not int or n <= 0 for n in (size, multiple, limit)):
            raise ValueError("invalid block dimensions")
        if size != elements:
            raise ValueError("requantization and hardware scale groups differ")
        addresses = form.registers[base].domain(xlen=instruction.form.xlen)
        return cls(Formula.symbol(src_name), Formula.symbol(dst_name), Formula.symbol(base),
                   Formula.symbol(rows), Formula.symbol(cols), size, multiple, limit, form.cases, addresses, source_format)

    def _modes(self) -> tuple[tuple[str, ...], dict[tuple[bool, ...], InstructionCase]]:
        """Each Boolean assignment selects at most one storage layout."""
        if not self.variants or not 1 <= len(self.variants[0].conditions) <= 12:
            raise ValueError("expected one to twelve Boolean selectors")
        fields = tuple(direct_field(expr) for expr, _ in self.variants[0].conditions)
        modes = {}
        for case in self.variants:
            bits = {direct_field(expr): bit for expr, bit in case.conditions if type(bit) is bool}
            if bits.keys() != set(fields) or len(bits) != len(case.conditions):
                raise ValueError("expected one Boolean value per selector")
            key = tuple(bits[name] for name in fields)
            if key in modes:
                raise ValueError("ambiguous packing mode")
            modes[key] = case
        return fields, modes

    def selector(self, output: str) -> str:
        """Only one Boolean operand may exactly control an optional destination."""
        fields, modes = self._modes()
        enabled = tuple(case.block_layout[output] is not None for case in modes.values())
        if len(set(enabled)) != 2:
            raise ValueError(f"expected conditional block {output}")
        matches = [key for key, column in zip(fields, zip(*modes, strict=True), strict=True) if column == enabled]
        if len(matches) != 1:
            raise ValueError(f"expected one selector for block {output}")
        return matches[0]

    def local(self, memory: str, *, group: Formula, width: Formula) -> Record:
        """Infer simple mode relationships, then prove them against the complete case table."""
        fields, modes = self._modes()
        # Factor constant, tied and mutually exclusive flags. More complex guards
        # can still be stated explicitly and checked by paired_rows.
        independent: dict[tuple[bool, ...], Formula] = {}
        guards = []
        for field, column in zip(fields, zip(*modes, strict=True), strict=True):
            flag = Formula.symbol(field)
            if len(set(column)) == 1:
                guards.append(flag if column[0] else negate(flag))
            elif column in independent:
                guards.append(independent[column] == flag)
            else:
                independent[column] = flag
        for i, (left, a) in enumerate(independent.items()):
            for right, b in list(independent.items())[:i]:
                if not any(x and y for x, y in zip(left, right, strict=True)):
                    guards.append(negate(all_of(a, b)))

        tiled = tuple(v.block_layout["tile"] is not None for v in self.variants)
        paired = tuple(v.block_layout["packing"] == 2 for v in self.variants)
        flags = [flag for col, flag in independent.items()
                 if all(not x or y for x, y in zip(col, paired, strict=True))]
        if not any(paired):
            flags = [Formula.constant(0)]
        if tiled not in independent or not flags:
            raise ValueError("expected a tile selector and independent packing flags")
        return self.paired_rows(
            memory=memory, group=group, width=width, packed_by=tuple(sorted(flags, key=str)),
            tiled=independent[tiled], guards=tuple(guards) or (Formula.constant(1),),
        )

    def paired_rows(self, *, memory: str, group: Formula, width: Formula,
                    packed_by: tuple[Formula, ...], tiled: Formula,
                    guards: tuple[Formula, ...]) -> Record:
        """Contiguous rows with one or two codes per byte. Check every Boolean selector combination."""
        fields, modes = self._modes()
        if not guards:
            raise ValueError("expected storage guards")
        valid = [Expr(str(test), set(fields)) for test in guards]
        if not packed_by:
            raise ValueError("expected a packing selector")
        packed, density = packed_by[0], 1 + packed_by[0]
        for flag in packed_by[1:]:
            packed, density = packed + flag, density + flag
        pair = Expr(str(packed), set(fields))
        tile = Expr(str(tiled), set(fields))
        for key in product((False, True), repeat=len(fields)):
            env = dict(zip(fields, map(int, key), strict=True))
            if all(test(env) for test in valid) != (key in modes):
                raise ValueError(f"local storage guard disagrees with ISA for {env}")
            if key not in modes:
                continue
            block = modes[key].block_layout
            count = pair(env)
            if (count is None or count not in (0, 1) or tile(env) not in (0, 1) or block["packing"] != 1 + count
                    or block["tile"] != (block.get("row_bytes", block["row_step"]) if tile(env) else None)):
                raise ValueError(f"packing disagrees with ISA for {env}")
        if not self.source_format or not self.source_format.isidentifier():
            raise ValueError("expected a named block input format")
        input_bytes = Formula.symbol(f"bytes.{self.source_format}")

        m, n = self.rows, self.columns
        groups = m * (n // group)
        row_step, column_step = consistent(
            ((b["row_step"], b.get("column_step", self.elements)) for b in (v.block_layout for v in self.variants)),
            "encoded block alignment",
        )
        return {
            "requires": all_of(*guards, m > 0, m % row_step == 0, m % density == 0,
                               n % width == 0, n % column_step == 0,
                               groups <= self.limit, groups % self.multiple == 0, n >= group, n % group == 0),
            "scope": "operand_only",
            "reads": [{"memory": memory, "row": self.src, "rows": m * n * input_bytes // width, "columns": width}],
            "writes": [{"memory": memory, "row": self.dst, "rows": m * n // (width * density), "columns": width,
                        "band_height": m // density, "band_pitch": 1 + tiled * (width - 1)}],
        }

    def aligned_scales(self, group: Formula, *, beat: int) -> Record:
        """Round the partial-group bound up to a full DMA beat."""
        if type(beat) is not int or beat < 1:
            raise ValueError("expected a positive beat width")
        bound = ceil_div(self.rows * self.columns // group, beat) * beat
        if self.scale_addresses is not None and self.scale_addresses.step != beat:
            raise ValueError("scale address alignment disagrees with the output port")
        return self.byte_scales(group, alignment=beat, partial_bytes=Bytes(bound))

    def byte_scales(self, group: Formula, *, alignment: int, partial_bytes: Bytes) -> Record:
        """One scale byte per group and row. The port supplies its partial-block byte bound."""
        if type(alignment) is not int or alignment <= 0:
            raise ValueError("expected positive alignment")
        groups = self.columns // group
        count = self.rows * groups
        base = Address(self.scales)
        exact = Transfer("scales [group][row]", base, Bytes(self.rows), Rows(groups), Bytes(self.rows))
        partial = Transfer("scale DMA byte bound", base, partial_bytes)
        fits = self.scales % alignment == 0
        if (addresses := self.scale_addresses) is not None:
            fits = all_of(fits, self.scales >= addresses.start, self.scales + partial_bytes.value <= addresses.stop)
        return footprint(
            exact.record(when=all_of(self.columns % group == 0, count % self.multiple == 0)),
            partial.record(when=any_of(self.columns % group != 0, count % self.multiple != 0)),
            when=all_of(self.rows != 0, self.columns >= group),
            requires=fits,
        )
