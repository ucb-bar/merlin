"""Bind a pure bit-vector equation to register fields or an immediate."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import islice, product
from math import lcm
from typing import TYPE_CHECKING, Literal

from ..numerics.arithmetic import validate_scalar
from ..numerics.words import WordOp
from ..views import Record
from .fields import OperandField

if TYPE_CHECKING:
    from ..indexed import Equation
    from .collective import LocalBarrier
    from .exchange import Exchange
    from .lane_memory import LaneTransfer
    from .rv32 import Operand, RegisterOperand
    from .vector_memory import StripTransfer
    from .vector_ops import LaneExpression, SetLength


@dataclass(frozen=True)
class LaneEquation:
    """The right operand may also be a field or a signed, split operand."""

    operation: WordOp
    destination: str
    left: str
    right: str
    bits: int = 32

    def __post_init__(self) -> None:
        names = self.destination, self.left, self.right
        if not all(isinstance(n, str) and n.isidentifier() for n in names) or len(set(names)) != 3:
            raise ValueError("expected distinct destination and source field names")
        if not isinstance(self.operation, WordOp) or type(self.bits) is not int or self.bits not in (8, 16, 32):
            raise ValueError("expected a typed integer operation and 8, 16 or 32-bit lanes")

    @property
    def description(self) -> str:
        return f"{self.destination} = {self.operation.value}({self.left}, {self.right}) [{self.bits} bits]"

    def record(self) -> Record:
        return {"destination": self.destination, "left": self.left, "right": self.right,
                "equation": self.operation.equation(self.bits)}


def register_fields(mode: Record) -> dict[str, OperandField]:
    """Apply the same effect boundary when a single operation is read outside a full catalog."""
    from .encoding import register_effects

    register_effects(mode)
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    if len(fields) != len(mode["operands"]):
        raise ValueError("duplicate operand field")
    return fields


def register_bank(ports: tuple[RegisterOperand, ...]) -> tuple[str, bool]:
    if not ports:
        raise ValueError("expected a register operand")
    bank, zero = ports[0].register_file, ports[0].hardwired_zero
    if (not isinstance(bank, str) or not bank or type(zero) is not bool
            or any(p.span != 1 or p.register_file != bank or p.hardwired_zero is not zero for p in ports)):
        raise ValueError("inconsistent register layout or bank")
    return bank, zero


def _registers(ports: list[Record], fields: dict[str, OperandField]) -> tuple[RegisterOperand, ...]:
    from .rv32 import RegisterOperand

    result = []
    for port in ports:
        f = fields[port["field"]]
        if (port["offset"], port["width"]) != (f.offset, f.width):
            raise ValueError("inconsistent register layout or bank")
        result.append(RegisterOperand(f, port["register_file"], port["access"], port["span"],
                                      port["hardwired_zero"], port.get("wait_for_readers", True)))
    return tuple(result)


def register_layout(ports: list[Record], fields: dict[str, OperandField]) -> tuple[str, bool]:
    return register_bank(_registers(ports, fields))


def register_inputs(
    mode: Record, *, literal: str | None = None,
) -> tuple[tuple[RegisterOperand, ...], tuple[OperandField, ...]]:
    """Read register ports and the pieces of a signed displacement or arithmetic literal."""
    fields = register_fields(mode)
    ports = _registers(mode["register_operands"], fields)
    names = [p.name for p in ports]
    if names != [key for key in fields if key in names]:
        raise ValueError("control ports must follow operand order")
    parts: tuple[OperandField, ...] = ()
    domains = mode["operand_domains"] if literal is None else mode.get("operand_domains", ())
    if domains:
        domain, = domains
        if literal is not None and (literal in names or domain["name"] != literal):
            raise ValueError("unexpected literal on register operation")
        parts = tuple(fields[key] for key in domain["fields"])
        width = sum(f.bit_width for f in parts)
        if (not 1 <= width <= 64 or domain["signed"] is not True
                or type(domain["step"]) is not int or domain["step"] != 1
                or (domain["minimum"], domain["maximum"]) != (-(1 << (width - 1)), (1 << (width - 1)) - 1)):
            raise ValueError("expected a signed byte displacement")
        names.extend(domain["fields"])
    elif literal is not None and literal not in names:
        parts = (fields[literal],)
        names.append(literal)
    if len(names) != len(fields) or set(names) != fields.keys():
        raise ValueError("operands must be distinct and complete")
    return ports, parts


@dataclass(frozen=True)
class RegisterPorts:
    """All inputs in operand order and one output, in the same register bank."""

    sources: tuple[str, ...]
    destination: str
    register_file: str
    hardwired_zero: bool

    def check(self, eq: Equation) -> None:
        """Each register supplies one value to the same thread, in encoded order."""
        if tuple(t.name for t in eq.inputs) != self.sources or eq.output.tensor.name != self.destination:
            raise ValueError("register equation disagrees with encoded destination or source order")
        if len(eq.axes) != 1 or any(r.projection() != eq.axes for r in (*eq.reads, eq.output)):
            raise ValueError("expected one pointwise register equation")

    def allocate(self, fields: dict[str, OperandField], *, xlen: int, destination_size: int = 1,
                 source_size: int = 1, reserve: int | None = None, alias: bool = True,
                 registers: int | None = None) -> dict[str, int]:
        """Find independent inputs. Prefer a separate output, allowing exact in-place writes last."""
        keys = (*self.sources, self.destination)
        sizes = (source_size,) * len(self.sources) + (destination_size,)
        if len(self.sources) > 3 or any(type(n) is not int or n not in (1, 2, 4, 8) for n in sizes):
            raise ValueError("expected at most three register sources and aligned groups of up to eight")
        excluded = {0} if self.hardwired_zero else set()
        if reserve is not None:
            excluded.add(reserve)

        def choices(key: str, size: int) -> tuple[range, ...]:
            domain = fields[key].domain(xlen=xlen)
            step = lcm(domain.step, size)
            stop = domain.stop if registers is None else min(domain.stop, registers - size + 1)
            starts = range(domain.start + (-domain.start % step), stop, step)
            groups = (range(i, i + size) for i in starts)
            # Each register occupied by another operand can exclude at most one aligned group.
            return tuple(islice((g for g in groups if excluded.isdisjoint(g)), sum(sizes) - size + 1))

        candidates = [choices(k, n) for k, n in zip(keys, sizes, strict=True)]
        fallback = None
        for *inputs, output in product(*candidates):
            occupied = {index for group in inputs for index in group}
            if len(occupied) != len(inputs) * source_size:
                continue
            allocation = {k: g.start for k, g in zip(keys, (*inputs, output), strict=True)}
            if occupied.isdisjoint(output):
                return allocation
            if alias and output in inputs and fallback is None:
                fallback = allocation
        if fallback is not None:
            return fallback
        raise ValueError("no independent register sources and observable destination for this equation")

    @classmethod
    def bind(cls, ports: tuple[RegisterOperand, ...]) -> RegisterPorts:
        reads = tuple(p.name for p in ports if p.access == "read")
        writes = tuple(p.name for p in ports if p.access == "write")
        if len(writes) != 1 or len(reads) + 1 != len(ports) or len(set(reads + writes)) != len(ports):
            raise ValueError("expected distinct register inputs and one destination")
        return cls(reads, writes[0], *register_bank(ports))

    @classmethod
    def decode(cls, mode: Record, fields: dict[str, OperandField]) -> RegisterPorts:
        return cls.bind(_registers(mode["register_operands"], fields))

    @classmethod
    def read(cls, mode: Record) -> RegisterPorts:
        fields = register_fields(mode)
        if (not mode.get("register_operands") or mode.get("operand_domains")
                or mode.get("mask_control") or mode.get("payloads")):
            raise ValueError(f"{mode['id']}: expected direct register operands")
        ports = cls.decode(mode, fields)
        if not ports.sources or {*ports.sources, ports.destination} != fields.keys():
            raise ValueError(f"{mode['id']}: expected only register inputs and one register destination")
        return ports


@dataclass(frozen=True)
class LaneBinding:
    """A checked single-register update. Immediate fragments run from low to high."""

    rule: LaneEquation
    register_file: str
    hardwired_zero: bool
    immediate: tuple[OperandField, ...]
    signed: bool

    @classmethod
    def read(cls, mode: Record) -> LaneBinding:
        try:
            row = mode["lane_operation"]
            body = row["equation"]
            validate_scalar(body)
            rule = LaneEquation(WordOp(body["name"]), row["destination"], row["left"], row["right"], body["result"][0])
            if rule.record() != row:
                raise ValueError("invalid equation or indirect operand")
            ports, immediate = register_inputs(mode, literal=rule.right)
            expected = {rule.destination: "write", rule.left: "read"}
            if not immediate:
                expected[rule.right] = "read"
            if {p.name: p.access for p in ports} != expected:
                raise ValueError("register directions differ from equation")
            if sum(f.bit_width for f in immediate) > rule.bits:
                raise ValueError("literal exceeds the lane width")
            return cls(rule, *register_bank(ports), immediate, bool(mode.get("operand_domains")))
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid lane operation ({error})") from error

    def literal(self, fields: dict[str, int]) -> int | None:
        if not self.immediate:
            return None
        value = width = 0
        for part in self.immediate:
            value |= fields[part.name] << width
            width += part.bit_width
        if self.signed and value & (1 << (width - 1)):
            value -= 1 << width
        return value & ((1 << self.rule.bits) - 1)


class MaskOp(Enum):
    """The declared register ports supply the predicate, fallback or stack marker."""

    SET = "Replace the active mask from the leader."
    FILTER = "Select active threads by predicate, using the leader fallback for an empty result."
    FILTER_NOT = "Select active threads by inverted predicate, with the same fallback."
    SPLIT = "Partition active threads on a predicate."
    SPLIT_NOT = "Partition active threads on the inverted predicate."
    JOIN = "Resume the deferred path or restore the parent mask."

    @property
    def inverted(self) -> bool:
        return self in (MaskOp.FILTER_NOT, MaskOp.SPLIT_NOT)

    @classmethod
    def read(cls, mode: Record) -> MaskOp:
        try:
            action = cls[mode["mask_control"].upper()]
        except (KeyError, AttributeError) as error:
            raise ValueError("unknown mask operation") from error
        ports = mode.get("register_operands", ())
        counts = (sum(p["access"] == "read" for p in ports), sum(p["access"] == "write" for p in ports))
        match action:
            case MaskOp.SET:
                allowed = {(1, 0)}
            case MaskOp.FILTER | MaskOp.FILTER_NOT:
                allowed = {(2, 0)}
            case MaskOp.SPLIT | MaskOp.SPLIT_NOT:
                allowed = {(1, 0), (1, 1)}
            case MaskOp.JOIN:
                allowed = {(0, 0), (1, 0)}
        fields = register_fields(mode)
        names = [p["field"] for p in ports]
        if (counts not in allowed or sum(counts) != len(ports)
                or mode["mask_control"] != action.name.lower()
                or names != [k for k in fields if k in names]):
            raise ValueError(f"{mode['id']}: invalid mask control ports")
        if ports:
            register_layout(ports, fields)
        return action


class WarpOp(Enum):
    """The warp declares which active lanes decide a conditional branch."""

    EQ = "Branch on equality."
    NE = "Branch on inequality."
    LT = "Branch on signed less-than."
    GE = "Branch on signed greater-than or equal."
    LTU = "Branch on unsigned less-than."
    GEU = "Branch on unsigned greater-than or equal."
    JUMP = "Jump relative to the PC and write the return address to active lanes."
    INDIRECT = "Jump relative to the leader's register and write the return address to active lanes."
    SPAWN_FIRST = "Start fresh warps 1 through count - 1 at the entry PC with lane zero active."
    SPAWN_ALL = "Start fresh warps 1 through count - 1 at the entry PC with all lanes active."
    ACTIVE = "Write the current active mask to active lanes."
    PC_RELATIVE = "Write the PC plus a signed byte displacement to active lanes."

    @property
    def description(self) -> str:
        return self.value

    @property
    def conditional(self) -> bool:
        return self in (WarpOp.EQ, WarpOp.NE, WarpOp.LT, WarpOp.GE, WarpOp.LTU, WarpOp.GEU)

    @property
    def spawns(self) -> bool:
        return self in (WarpOp.SPAWN_FIRST, WarpOp.SPAWN_ALL)

    def taken(self, left: int, right: int, bits: int) -> bool:
        if not self.conditional:
            raise ValueError("expected a conditional transfer")
        if self in (WarpOp.EQ, WarpOp.NE):
            return (left == right) == (self == WarpOp.EQ)
        compare = WordOp.SLT if self in (WarpOp.LT, WarpOp.GE) else WordOp.SLTU
        return bool(compare.evaluate(left, right, bits)) == (self in (WarpOp.LT, WarpOp.LTU))

    def check(self, width: int, ports: tuple[RegisterOperand, ...], parts: tuple[OperandField, ...]) -> None:
        register_bank(ports)
        reads = 2 if self.conditional or self.spawns else int(self == WarpOp.INDIRECT)
        writes = int(not self.conditional and not self.spawns)
        if (width % 8 or len(ports) != reads + writes or sum(p.access == "read" for p in ports) != reads
                or sum(p.access == "write" for p in ports) != writes):
            raise ValueError("unexpected ports or conflicting effects")
        if self == WarpOp.ACTIVE or self.spawns:
            if parts:
                raise ValueError("unexpected control displacement")
        elif not 1 <= sum(f.bit_width for f in parts) <= 64:
            raise ValueError("expected a signed byte displacement")

    @classmethod
    def read(cls, mode: Record) -> WarpOp:
        try:
            action = cls[mode["warp_operation"].upper()]
            if mode["warp_operation"] != action.name.lower():
                raise ValueError("invalid warp operation name")
            action.check(mode["width"], *register_inputs(mode))
            return action
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid warp control ({error})") from error


def displacement(mode: Record, values: dict[str, int]) -> int:
    """Concatenate low-first immediate pieces and sign extend once."""
    fields = {f["name"]: f["width"] for f in mode["operands"]}
    delta, = mode["operand_domains"]
    raw = shift = 0
    for key in delta["fields"]:
        raw |= values[key] << shift
        shift += fields[key]
    sign = 1 << (shift - 1)
    return (raw ^ sign) - sign


@dataclass(frozen=True)
class PortEffect:
    """An operation paired with the operands its equation uses, in word order."""
    effect: str | MaskOp | WarpOp | LocalBarrier | LaneTransfer | StripTransfer | SetLength | Exchange | LaneExpression
    ports: tuple[Operand, ...]


class WarpControl:
    """Bind mask operations to their explicit predicate, marker and fallback ports."""

    @staticmethod
    def spawn(count: RegisterOperand, entry: RegisterOperand, *, lanes: Literal["first", "all"]) -> PortEffect:
        """The prefix count includes the issuing warp. Only newly started warps take the entry PC."""
        if lanes not in ("first", "all"):
            raise ValueError("expected first or all lanes at spawn")
        return PortEffect(WarpOp.SPAWN_FIRST if lanes == "first" else WarpOp.SPAWN_ALL, (count, entry))

    @staticmethod
    def branch(taken: Literal["eq", "ne", "lt", "ge", "ltu", "geu"], lhs: RegisterOperand, rhs: RegisterOperand,
               offset: Operand) -> PortEffect:
        """The software target names the active threads that decide."""
        return PortEffect(WarpOp[taken.upper()], (lhs, rhs, offset))

    @staticmethod
    def jump(link: RegisterOperand, offset: Operand, *, base: RegisterOperand | None = None) -> PortEffect:
        """Relative to the PC, or to the leader's base register. Active threads keep the return address."""
        return PortEffect(WarpOp.JUMP, (link, offset)) if base is None else PortEffect(WarpOp.INDIRECT, (link, base, offset))

    @staticmethod
    def pc_relative(target: RegisterOperand, offset: Operand) -> PortEffect:
        return PortEffect(WarpOp.PC_RELATIVE, (target, offset))

    @staticmethod
    def active_mask(target: RegisterOperand) -> PortEffect:
        return PortEffect(WarpOp.ACTIVE, (target,))

    @staticmethod
    def activate(mask: RegisterOperand) -> PortEffect:
        return PortEffect(MaskOp.SET, (mask,))

    @staticmethod
    def barrier(selector: RegisterOperand, count: RegisterOperand, *, id_shift: int, drains: tuple[str, ...],
                contexts: int, slots: int | None = None) -> PortEffect:
        from .collective import LocalBarrier

        rule = LocalBarrier(selector.name, count.name, id_shift, drains, contexts, slots)
        return PortEffect(rule, (selector, count))

    @staticmethod
    def split(predicate: RegisterOperand, *, token: RegisterOperand | None = None, invert: bool = False) -> PortEffect:
        ports = (predicate,) if token is None else (token, predicate)
        return PortEffect(MaskOp.SPLIT_NOT if invert else MaskOp.SPLIT, ports)

    @staticmethod
    def join(token: RegisterOperand | None = None) -> PortEffect:
        return PortEffect(MaskOp.JOIN, () if token is None else (token,))

    @staticmethod
    def filter(predicate: RegisterOperand, fallback: RegisterOperand, *, invert: bool = False) -> PortEffect:
        return PortEffect(MaskOp.FILTER_NOT if invert else MaskOp.FILTER, (predicate, fallback))
