"""Natural-alignment transfers. A single instruction can reach different spaces in different lanes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import TYPE_CHECKING, Literal

from ..formulas import Formula, all_of, negate
from ..views import Record
from .effect_expression import Expr
from .effects import footprint, serialized
from .equations import Address, Bytes, Transfer
from .fields import OperandField
from .lane_ops import PortEffect, register_layout

if TYPE_CHECKING:
    from ..hardware.mailbox import RegisterPage
    from .rv32 import RegisterOperand, SignedOperand


@dataclass(frozen=True)
class Interleave:
    """Transpose adjacent buffers into rows of words with an optional XOR skew per group."""

    buffers: int
    buffer_bytes: int
    word_bytes: int
    skew: int = 0

    def __post_init__(self) -> None:
        for size in (self.buffers, self.buffer_bytes, self.word_bytes):
            if type(size) is not int or size < 1 or size & (size - 1):
                raise ValueError("interleave requires power-of-two geometry")
        if self.buffer_bytes < self.word_bytes or type(self.skew) is not int or self.skew < 0:
            raise ValueError("invalid interleave word or skew")

    @property
    def group(self) -> int:
        return self.buffers * self.buffer_bytes

    def map(self, address: Formula) -> Formula:
        group = address // self.group
        column = address // self.buffer_bytes % self.buffers
        row = address % self.buffer_bytes // self.word_bytes
        row = row ^ (group * self.skew % (self.buffer_bytes // self.word_bytes))
        return group * self.group + (row * self.buffers + column) * self.word_bytes + address % self.word_bytes


@dataclass(frozen=True)
class Window:
    """Half-open byte range. Addresses outside the windows use the default space."""

    name: str
    start: int
    stop: int
    layout: Interleave | None = None
    volatile: bool = False

    def __post_init__(self) -> None:
        if (not isinstance(self.name, str) or not self.name.isidentifier() or type(self.volatile) is not bool
                or type(self.start) is not int or type(self.stop) is not int or not 0 <= self.start < self.stop):
            raise ValueError("invalid lane address window")
        if self.layout is not None and (not isinstance(self.layout, Interleave)
                                        or self.start % self.layout.group or self.stop % self.layout.group):
            raise ValueError("interleave must cover complete groups")


class NoMemoryOrder(ValueError):
    """The word is decodable but does not order memory in the selected space."""


@dataclass(frozen=True)
class FenceMask:
    """Field equations for a cache request issued through the ordered memory path."""

    space: str
    release: str
    acquire: str

    def expressions(self, fields: set[str]) -> tuple[Expr, Expr]:
        if not isinstance(self.space, str) or not self.space.isidentifier():
            raise ValueError("expected a named address space")
        if not isinstance(self.release, str) or not isinstance(self.acquire, str):
            raise TypeError("expected cache order expressions")
        return Expr(self.release, fields), Expr(self.acquire, fields)


@dataclass(frozen=True)
class LaneFence:
    """Queue drains and ordered cache operations have distinct completion evidence."""

    drains: tuple[str, ...] = ()
    flush: tuple[str, ...] = ()
    invalidate_fetch: bool = False
    coalesce: bool = False
    acquire: tuple[str, ...] = ()
    selector: FenceMask | None = None
    warp_pending: str | None = None

    def __post_init__(self) -> None:
        for spaces in (self.drains, self.flush, self.acquire):
            if (not isinstance(spaces, tuple) or any(not isinstance(k, str) or not k.isidentifier() for k in spaces)
                    or len(set(spaces)) != len(spaces)):
                raise ValueError("expected distinct named address spaces")
        if self.warp_pending is not None:
            if (not isinstance(self.warp_pending, str) or not self.warp_pending.isidentifier()
                    or self.selector is not None or self.drains or self.flush or self.acquire
                    or self.coalesce or self.invalidate_fetch):
                raise ValueError("a warp retirement wait requires a single pending signal and no memory effects")
        elif self.selector is not None:
            if (not isinstance(self.selector, FenceMask) or self.drains or self.flush or self.acquire
                    or self.coalesce or self.invalidate_fetch):
                raise ValueError("a field-selected cache request cannot impose fixed fence effects")
        elif not (self.drains or self.flush or self.acquire):
            raise ValueError("expected a drain or cache request")
        if self.drains and not set(self.flush + self.acquire) <= set(self.drains):
            raise ValueError("cache requests must address drained spaces")
        if (type(self.invalidate_fetch) is not bool or type(self.coalesce) is not bool
                or self.coalesce and not (self.flush or self.acquire or self.invalidate_fetch)):
            raise ValueError("invalid cache maintenance policy")

    @classmethod
    def ordered(cls, space: str, *, release: Formula, acquire: Formula) -> LaneFence:
        """Select the release and acquire effects from decoded immediate fields."""
        if not isinstance(release, Formula) or not isinstance(acquire, Formula):
            raise TypeError("cache ordering requires field equations")
        return cls((), selector=FenceMask(space, str(release), str(acquire)))

    def resolve(self, fields: dict[str, int]) -> LaneFence:
        if not self.selector:
            if fields:
                raise ValueError("fixed fence cannot take operands")
            return self
        release, acquire = (expr(fields) for expr in self.selector.expressions(set(fields)))
        if release not in (0, 1) or acquire not in (0, 1):
            raise ValueError("indeterminate cache ordering")
        if not (release or acquire):
            raise NoMemoryOrder("no memory ordering selected")
        scope = (self.selector.space,)
        return LaneFence((), flush=scope if release else (), acquire=scope if acquire else ())

    @property
    def wait_inputs(self) -> tuple[str, ...]:
        return (self.warp_pending,) if self.warp_pending else self.drains

    @property
    def spaces(self) -> set[str]:
        if self.selector:
            return {self.selector.space}
        return set(self.drains + self.flush + self.acquire)

    @property
    def description(self) -> str:
        if self.warp_pending:
            return "Wait for prior instructions in this warp to retire."
        if self.selector:
            return f"Order {self.selector.space} accesses according to the release and acquire fields."
        text = f"Drain {', '.join(self.drains)} accesses on this core." if self.drains else "Order prior accesses."
        if self.flush:
            text += f" Flush {', '.join(self.flush)}."
        if self.acquire:
            text += f" Acquire {', '.join(self.acquire)}."
        return text + (" Invalidate instruction fetch." if self.invalidate_fetch else "")

    def record(self) -> Record:
        return {"drains": list(self.drains), "flush": list(self.flush),
                **({"warp_pending": self.warp_pending} if self.warp_pending else {}),
                **({"acquire": list(self.acquire)} if self.acquire else {}),
                **({"selector": asdict(self.selector)} if self.selector else {}),
                **({"invalidate_fetch": True} if self.invalidate_fetch else {}),
                **({"coalesce": True} if self.coalesce else {})}

    @classmethod
    def read(cls, mode: Record) -> LaneFence:
        try:
            row = mode["lane_fence"]
            result = cls(tuple(row["drains"]), tuple(row["flush"]),
                         warp_pending=row.get("warp_pending"),
                         invalidate_fetch=row.get("invalidate_fetch", False), coalesce=row.get("coalesce", False),
                         acquire=tuple(row.get("acquire", ())),
                         selector=FenceMask(**row["selector"]) if "selector" in row else None)
            if result.selector:
                result.selector.expressions({f["name"] for f in mode["operands"]})
            if (result.record() != row or bool(mode.get("operands")) != bool(result.selector)
                    or mode.get("register_operands")
                    or any(k in mode for k in ("payloads", "lane_operation", "mask_control", "vector_operation",
                                                "vector_transfer", "lane_transfer", "local_barrier", "scalar"))):
                raise ValueError("expected a fixed or immediate-selected memory fence")
            return result
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid lane fence ({error})") from error


@dataclass(frozen=True)
class LaneSpace:
    """Add the displacement at register width. RAM sees the low port bits and an optional prefix."""

    name: str
    base: str
    bits: int
    windows: tuple[Window, ...] = ()
    byteorder: Literal["little", "big"] = "little"
    ram_bytes: int | None = None
    prefix: int = 0
    port_bits: int | None = None

    def __post_init__(self) -> None:
        if (any(not isinstance(s, str) or not s.isidentifier() for s in (self.name, self.base))
                or self.byteorder not in ("little", "big") or type(self.bits) is not int or self.bits not in (32, 64)):
            raise ValueError("invalid lane address or byte order")
        if self.port_bits is not None and (type(self.port_bits) is not int or not 0 < self.port_bits < self.bits):
            raise ValueError("expected a narrower lane address port")
        limit = self.ram_limit
        if (type(limit) is not int or not 0 < limit <= 1 << self.address_bits
                or type(self.prefix) is not int or not 0 <= self.prefix < 1 << self.address_bits
                or self.prefix % (1 << (limit - 1).bit_length())):
            raise ValueError("expected RAM offsets disjoint from the address prefix")
        high = 0
        for w in self.windows:
            if not isinstance(w, Window) or w.start < high or w.stop > limit:
                raise ValueError("expected ordered disjoint windows in the address space")
            high = w.stop

    @property
    def address_bits(self) -> int:
        return self.port_bits if self.port_bits is not None else self.bits

    @property
    def ram_limit(self) -> int:
        return 1 << self.address_bits if self.ram_bytes is None else self.ram_bytes

    def load(self, size: int, *, signed: bool = False) -> LaneTransfer:
        return LaneTransfer(self, size, "load", signed)

    def store(self, size: int) -> LaneTransfer:
        return LaneTransfer(self, size, "store", False)


@dataclass(frozen=True)
class LaneTransfer:
    space: LaneSpace
    size: int
    direction: Literal["load", "store"]
    signed: bool

    def __post_init__(self) -> None:
        if (not isinstance(self.space, LaneSpace) or type(self.size) is not int or self.size not in (1, 2, 4, 8)
                or self.size * 8 > self.space.bits or self.direction not in ("load", "store")
                or type(self.signed) is not bool or self.signed and self.direction == "store"):
            raise ValueError("invalid lane access width or extension")
        if self.space.ram_limit % self.size:
            raise ValueError("a lane transfer could straddle the RAM boundary")
        for w in self.space.windows:
            if w.start % self.size or w.stop % self.size or w.layout and w.layout.word_bytes < self.size:
                raise ValueError("a lane transfer could straddle windows or interleaved words")

    @property
    def description(self) -> str:
        kind = "signed " if self.signed else ""
        return f"Per active lane, {self.direction} a {kind}{self.size * 8}-bit value."

    def record(self) -> Record:
        row = asdict(self)
        row["space"]["windows"] = list(row["space"]["windows"])
        if self.space.ram_bytes is None:
            del row["space"]["ram_bytes"], row["space"]["prefix"]
        if self.space.port_bits is None:
            del row["space"]["port_bits"]
        return row

    @classmethod
    def read(cls, record: Record) -> LaneTransfer:
        raw = dict(record["space"])
        windows = []
        for entry in raw.pop("windows"):
            parts = dict(entry)
            layout = parts.pop("layout")
            windows.append(Window(**parts, layout=None if layout is None else Interleave(**layout)))
        result = cls(LaneSpace(**raw, windows=tuple(windows)), record["size"], record["direction"], record["signed"])
        if result.record() != record:
            raise ValueError("noncanonical access")
        return result


class AccessType(Enum):
    """Size and extension of a memory operand. Full words need no extension."""
    I8 = (1, True)
    I16 = (2, True)
    I32 = (4, True)
    I64 = (8, True)
    U8 = (1, False)
    U16 = (2, False)
    U32 = (4, False)
    U64 = (8, False)


@dataclass(frozen=True)
class LaneAddress:
    base: RegisterOperand
    offset: SignedOperand


@dataclass(frozen=True)
class LaneLoad:
    address: LaneAddress
    transfer: LaneTransfer


@dataclass(frozen=True)
class LaneMemory:
    """Access the selected space using the register and displacement in the equation."""
    space: LaneSpace

    def load(self, address: LaneAddress, element: AccessType) -> LaneLoad:
        if address.base.name != self.space.base:
            raise ValueError("load address disagrees with the memory base")
        size, signed = element.value
        return LaneLoad(address, self.space.load(size, signed=signed and size * 8 < self.space.bits))

    def store(self, address: LaneAddress, source: RegisterOperand, element: AccessType) -> PortEffect:
        if address.base.name != self.space.base or source.access != "read":
            raise ValueError("expected the memory base and a readable store source")
        size, _ = element.value
        return PortEffect(self.space.store(size), (address.base, source, address.offset))


@dataclass(frozen=True)
class AccessBinding:
    rule: LaneTransfer
    data: str
    bank: str
    zero: bool
    displacement: tuple[OperandField, ...]

    @classmethod
    def read(cls, mode: Record) -> AccessBinding:
        try:
            rule = LaneTransfer.read(mode["lane_transfer"])
            fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
            ports = mode["register_operands"]
            bank, zero = register_layout(ports, fields)
            base = rule.space.base
            data, = (p["field"] for p in ports if p["field"] != base)
            direction = "read" if rule.direction == "store" else "write"
            if (len(ports) != 2 or {p["field"]: p["access"] for p in ports} != {base: "read", data: direction}
                    or any(k in mode for k in ("payloads", "lane_operation", "vector_operation", "vector_transfer",
                                               "scalar", "mask_control"))):
                raise ValueError("expected a base and one data port")
            domain, = mode["operand_domains"]
            parts = tuple(fields[key] for key in domain["fields"])
            width = sum(f.bit_width for f in parts)
            names = [base, data, *domain["fields"]]
            if (len(names) != len(fields) or set(names) != fields.keys() or not 1 <= width <= rule.space.bits
                    or domain["signed"] is not True or type(domain["step"]) is not int or domain["step"] != 1
                    or (domain["minimum"], domain["maximum"]) != (-(1 << (width - 1)), (1 << (width - 1)) - 1)):
                raise ValueError("expected a signed byte displacement")
            return cls(rule, data, bank, zero, parts)
        except (TypeError, IndexError, KeyError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid lane transfer ({error})") from error

    def footprint(self, *, page: RegisterPage | None = None) -> Record:
        """Project one active lane into RAM or onto a selected register page."""
        space = self.rule.space
        width = 0
        raw = Formula.constant(0)
        for part in self.displacement:
            raw = raw | (Formula.symbol(part.name) << width)
            width += part.bit_width
        sign = 1 << (width - 1)
        # RAM aliases share an offset. A register transaction requires a canonical bus address.
        offset_mask = (1 << space.bits) - 1 if page is not None else ((1 << space.address_bits) - 1) ^ space.prefix
        linear = (Formula.symbol(space.base) + ((raw ^ sign) - sign)) & offset_mask
        name = "lane_address"
        while name in (space.base, self.data, *(p.name for p in self.displacement)):
            name += "_"
        addr = Formula.symbol(name)
        size = Bytes(self.rule.size)
        regions: list[Record] = []
        outside = Formula.constant(1)
        safe = addr % self.rule.size == 0
        if page is not None:
            page.check_space(space)
            safe = all_of(safe, addr >= page.base, addr <= page.base + page.size - self.rule.size)
        elif space.ram_limit < 1 << space.address_bits:
            safe = all_of(safe, addr < space.ram_limit)
        for w in space.windows:
            inside = all_of(addr >= w.start, addr < w.stop)
            outside = all_of(outside, negate(inside))
            if w.volatile:
                safe = all_of(safe, negate(inside))
                continue
            mapped = w.layout.map(addr) if w.layout else addr
            regions.append(Transfer(w.name, Address(mapped), size).record(when=inside))
        regions.append(Transfer(space.name, Address(addr), size).record(when=outside))
        return serialized(footprint(*regions, values={name: linear}, requires=safe))
