"""Ordered register writes commit one command. Completion requires an observed idle read."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256

from ..isa.encoding import decode_payload, encode, encode_payload
from ..isa.policy import form_restrictions
from ..views import Record

if TYPE_CHECKING:
    from ..isa.lane_memory import LaneSpace
    from ..model import Design
    from .components import Component


def widths(**fields: int | None) -> dict[str, int]:
    """Narrow named payload fields. Absent fields must be zero on the parent wire."""
    if any(width is not None and (type(width) is not int or width <= 0) for width in fields.values()):
        raise ValueError("expected a positive field width or None for an absent field")
    return {field: 0 if width is None else width for field, width in fields.items()}


@dataclass(frozen=True)
class RegisterPage:
    """A local register page and the bits ORed into physical addresses by the fabric."""

    space: str
    base: int
    size: int
    prefix: int = 0

    def __post_init__(self) -> None:
        if (not self.space.isidentifier() or any(type(x) is not int or x < 0
                                                 for x in (self.base, self.size, self.prefix))
                or not self.size or self.size & (self.size - 1) or self.base % self.size
                or self.prefix & (self.base | (self.size - 1))):
            raise ValueError("expected a disjoint address prefix and an aligned power-of-two register page")

    def offset(self, space: str, address: int, width: int) -> int:
        if (space != self.space or type(address) is not int or type(width) is not int or width <= 0
                or address % width or not self.base <= address <= self.base + self.size - width):
            raise ValueError("access outside canonical register page or unaligned")
        return address - self.base

    def check_space(self, space: LaneSpace) -> None:
        end = self.base + self.size
        if (space.name != self.space or (self.prefix | (end - 1)) >= 1 << space.address_bits
                or any(w.start < end and self.base < w.stop for w in space.windows)):
            raise ValueError("address space does not expose the mailbox page")
        if space.ram_bytes is not None and (self.base < space.ram_bytes or self.prefix != space.prefix):
            raise ValueError("mailbox must share the address prefix and lie outside RAM")


@dataclass(frozen=True)
class CommandPort:
    """One header word and fixed-width payload registers from a separate component ISA."""

    target: str
    implementation_sha256: str
    word_bits: int
    payload_bits: int
    registers: tuple[str, ...]
    pins: tuple[tuple[str, int], ...]
    headers: tuple[tuple[str, int], ...]
    stores: tuple[tuple[str, int, int, int | None], ...]
    unavailable: tuple[tuple[str, str], ...] = ()
    field_bits: tuple[tuple[str, str, int], ...] = ()

    def __post_init__(self) -> None:
        names = {name for name, _ in self.headers}
        excluded = dict(self.unavailable)
        if (len(excluded) != len(self.unavailable) or not excluded.keys() < names
                or any(not isinstance(why, str) or not why.strip() for why in excluded.values())):
            raise ValueError("expected distinct known command exclusions with reasons and a usable port")

    def without(self, **reasons: str) -> CommandPort:
        """Restrict an instance while retaining the parent encoding for diagnostics."""
        return replace(self, unavailable=tuple(sorted((*self.unavailable, *reasons.items()))))

    @classmethod
    def bind(cls, receiver: Design, registers: tuple[str, ...], *,
             field_bits: Mapping[str, Mapping[str, int]] | None = None, **pins: int) -> CommandPort:
        """Select a subset of the parent encoding. A zero-width field must be zero on the wire."""
        modes = receiver.isa["instructions"]
        blocked = dict(form_restrictions(receiver, exclude_hw_ctrl=False))
        if not registers or len(set(registers)) != len(registers):
            raise ValueError("expected distinct payload registers")
        bits = receiver.isa["xlen"]
        words = []
        widths = set()
        limits = dict(field_bits or {})
        narrowed = []
        for mode in modes:
            name = mode["id"]
            forms = [p for p in mode.get("payloads", ()) if f"{name}.{p['name']}" not in blocked]
            if not forms or name in blocked:
                continue
            if any(r["register"] not in registers or r["width"] != bits for p in forms for r in p["registers"]):
                raise ValueError(f"{name}: incompatible gateway payload registers")
            for form in forms:
                key = name if len(mode["payloads"]) == 1 else f"{name}.{form['name']}"
                for field, width in limits.pop(key, {}).items():
                    matches = [f for r in form["registers"] for f in r["fields"] if f["name"] == field]
                    if (len(matches) != 1 or type(width) is not int or not 0 <= width < matches[0]["width"]
                            or matches[0].get("minimum", 0) >= 1 << width):
                        raise ValueError(f"{key}.{field}: expected a narrower field in one payload register")
                    narrowed.append((key, field, width))
            widths.add(mode["width"])
            words.append((name, encode(modes, name, pins)))
        if limits:
            raise ValueError(f"unknown gateway payloads {sorted(limits)}")
        if len(widths) != 1:
            raise ValueError("gateway requires supported commands with a uniform header width")
        formats = receiver.numerics["formats"]
        stores = []
        for name, memory in receiver.software["memories"].items():
            row_bits = memory["row_elements"] * formats[memory["format"]]["bits"]
            if row_bits < 8 or row_bits % 8:
                raise ValueError(f"{name}: gateway requires byte-aligned memory rows")
            stores.append((name, memory["bytes"], row_bits // 8, memory["banks"]))
        capacity = {name: n // row for name, n, row, _ in stores}
        for mode in modes:
            for form in mode.get("payloads", ()):
                for port in form["registers"]:
                    for field in port["fields"]:
                        if not (store := field.get("row_store")):
                            continue
                        rows = field["maximum"] + int(not field["exclusive_end"])
                        if capacity.get(store) != rows:
                            raise ValueError(f"{mode['id']}: row binding disagrees with {store} capacity")
        return cls(receiver.name, canonical_sha256(receiver.implementation()), widths.pop(), bits, registers,
                   tuple(sorted(pins.items())), tuple(words), tuple(stores), field_bits=tuple(sorted(narrowed)))

    @property
    def enabled(self) -> dict[str, int]:
        excluded = dict(self.unavailable)
        return {name: word for name, word in self.headers if name not in excluded}

    @property
    def commands(self) -> tuple[str, ...]:
        return tuple(self.enabled)

    def matches(self, receiver: Design) -> bool:
        if receiver.name != self.target or canonical_sha256(receiver.implementation()) != self.implementation_sha256:
            return False
        limits: dict[str, dict[str, int]] = {}
        for key, field, width in self.field_bits:
            limits.setdefault(key, {})[field] = width
        try:
            original = CommandPort.bind(receiver, self.registers, field_bits=limits, **dict(self.pins))
        except ValueError:
            return False
        return replace(self, unavailable=()) == original

    def decode(self, receiver: Design, commands: tuple[tuple[int, ...], ...]) -> list[Record]:
        """Check payload selectors, availability, field ranges, alignment and reserved bits.

        The packet is an encoding witness. Controller state and execution
        constraints require a separate, ordered replay.
        """
        result = self.inspect(receiver, commands)
        for row in result:
            if "unavailable" in row:
                raise ValueError(f"{row['instruction']} unavailable on this instance: {row['unavailable']}")
        return result

    def inspect(self, receiver: Design, commands: tuple[tuple[int, ...], ...]) -> list[Record]:
        """Identify incompatible instance commands in an otherwise canonical capture."""
        if not self.matches(receiver):
            raise ValueError("gateway receiver differs from the selected ISA or storage geometry")
        modes = {row["id"]: row for row in receiver.isa["instructions"]}
        names = {word: name for name, word in self.headers}
        blocked = dict(form_restrictions(receiver, exclude_hw_ctrl=False))
        result: list[Record] = []
        excluded = dict(self.unavailable)
        limits = {(key, field): width for key, field, width in self.field_bits}
        for word, *operands in commands:
            if (type(word) is not int or word not in names or len(operands) != len(self.registers)
                    or any(type(o) is not int or not 0 <= o < 1 << self.payload_bits for o in operands)):
                raise ValueError("unexpected gateway header or payload geometry")
            name = names[word]
            values = dict(zip(self.registers, operands, strict=True))
            form, fields = decode_payload(modes[name], values)
            key = f"{name}.{form}"
            if key in blocked:
                raise ValueError(blocked[key].why())
            encoded = encode_payload(modes[name], form, fields)
            if any(encoded.get(k, 0) != v for k, v in values.items()):
                raise ValueError(f"{key}: noncanonical gateway payload")
            row: Record = {"instruction": name, "form": form, "fields": fields}
            if name in excluded:
                row["unavailable"] = excluded[name]
            elif limits:
                selector = name if len(modes[name]["payloads"]) == 1 else key
                for register in fields.values():
                    for field, value in register.items():
                        width = limits.get((selector, field))
                        if width is not None and not 0 <= value < 1 << width:
                            row["unavailable"] = f"{selector}.{field}={value} exceeds {width} instance bits"
            result.append(row)
        return result


@dataclass(frozen=True)
class Access:
    """A single observed event, with an offset relative to the selected mailbox."""

    operation: str
    offset: int | None = None
    value: int | None = None


@dataclass(frozen=True)
class Mailbox:
    """Each payload lists register byte offsets, least significant word first."""

    word_bits: int
    store: str
    load: str
    payloads: tuple[tuple[int, ...], ...]
    submit: int
    busy: int
    fences: tuple[str, ...]
    page: RegisterPage
    port: CommandPort
    flush_before_drain: tuple[str, ...] = ()
    busy_values: tuple[int, ...] = (0, 1)

    def __post_init__(self) -> None:
        names = (self.store, self.load, *self.fences)
        offsets = (*self.writes, self.busy)
        if (type(self.word_bits) is not int or self.word_bits not in (8, 16, 32, 64)
                or not self.payloads or any(not group for group in self.payloads) or not self.fences
                or not isinstance(self.page, RegisterPage) or len(self.busy_values) < 2 or 0 not in self.busy_values
                or len(set(self.busy_values)) != len(self.busy_values)
                or any(type(v) is not int or not 0 <= v < 1 << self.word_bits for v in self.busy_values)
                or any(not op.isidentifier() for op in names) or len(set(names)) != len(names)
                or len(set(offsets)) != len(offsets)
                or any(type(o) is not int or o < 0 or o % (self.word_bits // 8) for o in offsets)):
            raise ValueError("invalid mailbox format, operations or offsets")

        if (not isinstance(self.port, CommandPort) or self.port.word_bits != self.word_bits
                or len(self.payloads) != len(self.port.registers)
                or any(len(group) * self.word_bits != self.port.payload_bits for group in self.payloads)):
            raise ValueError("mailbox and command interface widths differ")
        if max(offsets) + self.word_bits // 8 > self.page.size:
            raise ValueError("register offsets exceed mailbox page")

    def check_issuer(self, issuer: Component, pointer_bits: int) -> None:
        """Check decoded operand roles, address spaces, bus width and ordered completion scopes."""
        transfers = dict(issuer.transfers)
        page = self.page
        if page.base + page.size > 1 << pointer_bits:
            raise ValueError("mailbox does not fit issuer address width")
        for name, direction in ((self.store, "store"), (self.load, "load")):
            rule = transfers.get(name)
            if not rule or rule.direction != direction or rule.size * 8 != self.word_bits:
                raise ValueError(f"{name}: expected an available {self.word_bits}-bit mailbox {direction}")
            space = rule.space
            if space.bits != pointer_bits:
                raise ValueError(f"{name}: issuer and mailbox address widths differ")
            page.check_space(space)
        if transfers[self.store].space.byteorder != transfers[self.load].space.byteorder:
            raise ValueError("inconsistent mailbox byte order")
        effects = dict(issuer.fences)
        if not set(self.fences) <= effects.keys():
            raise ValueError("mailbox requires available core-local fence operations")
        if any(effects[name].invalidate_fetch or effects[name].selector
               for name in self.fences):
            raise ValueError("mailbox observations establish only fixed data fence effects")
        flushed = {space for name in self.fences[:-1] for space in effects[name].flush}
        if not set(self.flush_before_drain) <= flushed or page.space not in effects[self.fences[-1]].drains:
            raise ValueError("mailbox requires a flush followed by a drain of its address space")

    @property
    def writes(self) -> tuple[int, ...]:
        return (*(offset for group in self.payloads for offset in group), self.submit)

    def completed(self, events: tuple[Access, ...]) -> tuple[tuple[int, ...], ...]:
        """Decode through the final idle poll. A posted destination can still have pending writes."""
        writes = self.writes
        headers = set(self.port.enabled.values())
        pending: dict[int, int] = {}
        commands = []
        dirty = False
        fence = 0
        for event in events:
            if event.operation in self.fences:
                if (not dirty or pending or event.offset is not None or event.value is not None
                        or fence == len(self.fences) or event.operation != self.fences[fence]):
                    raise ValueError("unexpected fence or incomplete payload")
                fence += 1
                continue
            if (type(event.offset) is not int or type(event.value) is not int
                    or not 0 <= event.value < 1 << self.word_bits):
                raise ValueError("a register event needs an offset and observed word")
            if event.operation == self.store:
                if fence or event.offset != writes[len(pending)]:
                    raise ValueError("out-of-order register write or missing completion")
                pending[event.offset] = event.value
                if event.offset == self.submit:
                    if event.value not in headers:
                        raise ValueError("unrecognized or unavailable gateway command header")
                    operands = tuple(sum(pending[offset] << (i * self.word_bits) for i, offset in enumerate(group))
                                     for group in self.payloads)
                    commands.append((event.value, *operands))
                    pending.clear()
                    dirty = True
            elif event.operation == self.load:
                if not dirty or pending or event.offset != self.busy or fence != len(self.fences):
                    raise ValueError("unexpected completion read")
                if event.value not in self.busy_values:
                    raise ValueError("invalid mailbox busy status")
                if event.value == 0:
                    dirty = False
                    fence = 0
            else:
                raise ValueError("unrecognized register event")
        if pending or dirty or not commands:
            raise ValueError("missing command, payload or idle observation")
        return tuple(commands)
