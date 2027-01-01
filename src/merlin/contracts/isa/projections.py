"""Recover physical interfaces common to every described numerical case."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import product
from typing import Literal, TypeVar

from ..formulas import Formula, all_of, any_of, ceil_div, negate
from ..views import Record
from .effect_expression import Expr
from .effects import footprint
from .equations import Address, Bytes, Rows, Transfer
from .fields import payload_domain
from .operands import results
from .rocc import Form, InstructionCatalog
from .rocc_binding import Fields

T = TypeVar("T")


def _common(values: Iterable[T], description: str) -> T:
    items = list(values)
    if not items or any(item != items[0] for item in items[1:]):
        raise ValueError(f"missing or inconsistent {description}")
    return items[0]


def _direct(value: object) -> str:
    match value:
        case ["this", str(name)] if name.isidentifier():
            return name
    raise ValueError(f"expected a direct field, got {value}")


def load_context(variants: list[Record]) -> tuple[str, int, str]:
    """Only a host read's pitch selects the stream. Other retained operands may use different banks."""
    contexts: set[tuple[str, int, str]] = set()
    for case in variants:
        (source,) = (x for x in case["reads"] if isinstance(x, dict) and x["memory"] == "host")
        match source["stride"]:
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
    scope: Formula
    pitch: Formula
    fields: Fields

    def flag(self, name: str) -> Formula:
        """A width or mode selector belongs to the same retained bank as the pitch."""
        field = self.form.registers[name]
        if field.bit_width != 1 or field.step != 1:
            raise ValueError(f"{self.command}: expected a one-bit control for {name}")
        return self.fields[name]

    @classmethod
    def resolve(
        cls, isa: InstructionCatalog, command: str, *, shared_pitch: tuple[Form, str] | None = None,
    ) -> LoadPort:
        aliases = isa.aliases
        physical = {name: alias for alias, name in aliases.items()}
        load = isa[aliases.get(command, command)]
        (payload,) = load.payloads
        if payload.availability in ("disabled", "reserved"):
            raise ValueError(f"unavailable load {command}")
        name, slot, field = load_context(payload.behavior["cases"])
        settings = [
            (op, form) for op in isa.instructions for form in op.payloads
            if form.name == name and form.availability not in ("disabled", "reserved") and form.behavior.get("bank")
        ]
        if len(settings) != 1:
            raise ValueError(f"expected one active banked setting for {command}")
        ((config, form),) = settings
        if shared_pitch is not None and (form is not shared_pitch[0] or field != shared_pitch[1]):
            raise ValueError("expected the shared host pitch in a load context")
        selector = form.behavior["bank"]
        if not form.registers[selector].accepts(slot, xlen=config.form.xlen):
            raise ValueError("invalid load context index")
        setting = f"{physical.get(config.name, config.name)}.{name}"
        scope = f"{setting}.{selector}{slot}"
        fields = Fields(form.registers, scope=scope)
        return cls(physical.get(load.name, load.name), setting, form, slot, Formula.symbol(scope), fields[field], fields)


def cases(instructions: list[Record], command: str) -> list[Record]:
    """Resolve a single available form. Never pick a convenient alternative implicitly."""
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
    def derive(cls, variants: list[Record], *, direction: Literal["load", "store"], memory: str,
               setting: tuple[str, ...] | tuple[str, int], port: Formula) -> RowDMA:
        if direction not in ("load", "store"):
            raise ValueError("invalid transfer direction")
        geometry = []
        for case in variants:
            if case["op"] not in ("move", "rescale"):
                raise ValueError("expected a move or conversion")
            src, = (r for r in case["reads"] if isinstance(r, dict))
            dst, = case["writes"]
            host, local = (src, dst) if direction == "load" else (dst, src)
            if (host["memory"] != "host" or local["memory"] != memory or any(
                    tile.get("transposed") or tile.get("through") or tile.get("accumulate") for tile in (src, dst))
                    or local.get("stride") is not None or host.get("rows") is not None or host.get("columns") is not None):
                raise ValueError("expected a direct rectangular transfer")
            pitch = host["stride"]
            if not isinstance(pitch, list) or pitch[:-1] != ["last", *setting] or not isinstance(pitch[-1], str):
                raise ValueError("host pitch reads a different setting")
            geometry.append((_direct(host["at"]), _direct(local["at"]), _direct(local["rows"]),
                             _direct(local["columns"]), pitch[-1]))
        address, row, rows, columns, field = _common(geometry, "transfer geometry")
        return cls(direction, Formula.symbol(address), Formula.symbol(row), Formula.symbol(rows),
                   Formula.symbol(columns), getattr(port, field))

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
    variants: tuple[Record, ...] = ()
    scale_addresses: range | None = None

    @classmethod
    def derive(cls, variants: list[Record]) -> BlockOutputs:
        signatures = []
        for case in variants:
            (op, sources, codes), (other, shared, scales) = results(case)
            if not codes or not scales or (op, other) != ("block_codes", "block_scales") or sources != shared:
                raise ValueError("expected codes and scales of the same input")
            src, = sources
            block = case["block"]
            m, n = block["rows"], block["columns"]
            if (src["memory"] != codes["memory"] or scales["memory"] != "host" or block["order"] != "block_major"
                    or scales["stride"] != m or scales["columns"] != m
                    or scales["rows"] != ["//", n, block["elements"]]):
                raise ValueError("unsupported block output layout")
            signatures.append((_direct(src["at"]), _direct(codes["at"]), _direct(scales["at"]),
                               _direct(m), _direct(n), block["elements"], block["multiple"], block["limit"]))
        src_name, dst_name, base, rows, cols, size, multiple, limit = _common(signatures, "block output geometry")
        if any(type(n) is not int or n <= 0 for n in (size, multiple, limit)):
            raise ValueError("invalid block dimensions")
        return cls(Formula.symbol(src_name), Formula.symbol(dst_name), Formula.symbol(base),
                   Formula.symbol(rows), Formula.symbol(cols), size, multiple, limit, tuple(variants))

    @classmethod
    def from_command(cls, instructions: list[Record], name: str, *, elements: int) -> BlockOutputs:
        """Require a Boolean encoding before proving the selector table by enumeration."""
        variants = cases(instructions, name)
        op, = (entry for entry in instructions if entry["id"] == name)
        form, = op.get("payloads") or [op]
        fields = [field for reg in form["registers"] for field in reg["fields"]]
        for selector in {_direct(expr) for variant in variants for expr, _ in variant["when"]}:
            matches = [field for field in fields if field["name"] == selector]
            if len(matches) != 1 or matches[0]["width"] != 1 or matches[0]["step"] != 1:
                raise ValueError(f"{name} needs one Boolean field for {selector}")
        result = cls.derive(variants)
        if result.elements != elements:
            raise ValueError("requantization and hardware scale groups differ")
        return replace(result, scale_addresses=payload_domain(form, str(result.scales)))

    def local(self, memory: str, *, group: Formula, width: Formula, input_bytes: Formula) -> Record:
        """Infer simple mode relationships, then prove them against the complete case table."""
        if not self.variants:
            raise ValueError("expected a decoded block instruction")
        fields = [_direct(expr) for expr, _ in self.variants[0]["when"]]
        if not fields or len(fields) > 12:
            raise ValueError("expected one to twelve Boolean selectors")
        rows = [{_direct(expr): bit for expr, bit in variant["when"]} for variant in self.variants]
        if any(row.keys() != set(fields) for row in rows):
            raise ValueError("every block variant must resolve the same selectors")

        # Factor constant, tied and mutually exclusive flags. More complex guards
        # can still be stated explicitly and checked by paired_rows.
        independent: dict[tuple[bool, ...], Formula] = {}
        guards = []
        for field in fields:
            column = tuple(row[field] for row in rows)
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

        tiled = tuple(v["block"]["tile"] is not None for v in self.variants)
        paired = tuple(v["block"]["packing"] == 2 for v in self.variants)
        flags = [flag for col, flag in independent.items()
                 if all(not x or y for x, y in zip(col, paired, strict=True))]
        if not any(paired):
            flags = [Formula.constant(0)]
        if tiled not in independent or not flags:
            raise ValueError("expected a tile selector and independent packing flags")
        return self.paired_rows(memory=memory, group=group, width=width, input_bytes=input_bytes,
                                packed_by=tuple(sorted(flags, key=str)), tiled=independent[tiled], guards=tuple(guards) or (Formula.constant(1),))

    def paired_rows(self, *, memory: str, group: Formula, width: Formula,
                    input_bytes: Formula, packed_by: tuple[Formula, ...], tiled: Formula,
                    guards: tuple[Formula, ...]) -> Record:
        """Contiguous rows with one or two codes per byte. Check every Boolean selector combination."""
        modes: dict[tuple[int, ...], Record] = {}
        fields = sorted({_direct(expr) for case in self.variants for expr, _ in case["when"]})
        if not self.variants or not guards or len(fields) > 12:
            raise ValueError("expected ISA cases with guards on at most twelve selectors")
        for case in self.variants:
            flags = {_direct(expr): int(bit) for expr, bit in case["when"] if type(bit) is bool}
            if len(flags) != len(case["when"]) or len(flags) != len(fields):
                raise ValueError("expected one Boolean value per selector")
            key = tuple(flags[name] for name in fields)
            if key in modes:
                raise ValueError("ambiguous packing mode")
            modes[key] = case
        valid = [Expr(str(test), set(fields)) for test in guards]
        if not packed_by:
            raise ValueError("expected a packing selector")
        packed, density = packed_by[0], 1 + packed_by[0]
        for flag in packed_by[1:]:
            packed, density = packed + flag, density + flag
        pair = Expr(str(packed), set(fields))
        tile = Expr(str(tiled), set(fields))
        for key in product((0, 1), repeat=len(fields)):
            env = dict(zip(fields, key, strict=True))
            if all(test(env) for test in valid) != (key in modes):
                raise ValueError(f"local storage guard disagrees with ISA for {env}")
            if key not in modes:
                continue
            block = modes[key]["block"]
            count = pair(env)
            if (count is None or count not in (0, 1) or tile(env) not in (0, 1) or block["packing"] != 1 + count
                    or block["tile"] != (block.get("row_bytes", block["row_step"]) if tile(env) else None)):
                raise ValueError(f"packing disagrees with ISA for {env}")
        m, n = self.rows, self.columns
        groups = m * (n // group)
        row_step, column_step = _common(
            ((b["row_step"], b.get("column_step", self.elements)) for b in (v["block"] for v in self.variants)),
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
