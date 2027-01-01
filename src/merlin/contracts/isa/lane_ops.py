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
    from .vector_ops import SetLength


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

    def record(self) -> Record:
        return {"destination": self.destination, "left": self.left, "right": self.right,
                "equation": self.operation.equation(self.bits)}


def register_layout(ports: list[Record], fields: dict[str, OperandField]) -> tuple[str, bool]:
    bank, zero = ports[0]["register_file"], ports[0]["hardwired_zero"]
    if not isinstance(bank, str) or not bank or type(zero) is not bool:
        raise ValueError("missing register bank or zero policy")
    for port in ports:
        f = fields[port["field"]]
        if (port["span"] != 1 or port["register_file"] != bank or port["hardwired_zero"] is not zero
                or (port["offset"], port["width"]) != (f.offset, f.width)):
            raise ValueError("inconsistent register layout or bank")
    return bank, zero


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
    def read(cls, mode: Record) -> RegisterPorts:
        ports = mode.get("register_operands", [])
        fields = {field["name"]: OperandField(**field) for field in mode["operands"]}
        reads = tuple(p["field"] for p in ports if p["access"] == "read")
        writes = tuple(p["field"] for p in ports if p["access"] == "write")
        if (not reads or len(writes) != 1 or len(reads) + 1 != len(ports)
                or len(ports) != len(fields) or set(reads + writes) != fields.keys()
                or mode.get("operand_domains") or mode.get("mask_control") or mode.get("payloads")):
            raise ValueError(f"{mode['id']}: expected only register inputs and one register destination")
        return cls(reads, writes[0], *register_layout(ports, fields))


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
            if rule.record() != row or mode.get("payloads"):
                raise ValueError("invalid equation or indirect operand")
            return cls._bind(rule, mode)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid lane operation ({error})") from error

    @classmethod
    def _bind(cls, rule: LaneEquation, mode: Record) -> LaneBinding:
        fields = {field["name"]: OperandField(**field) for field in mode["operands"]}
        ports = mode["register_operands"]
        expected = {rule.destination: "write", rule.left: "read"}
        if any(port["field"] == rule.right for port in ports):
            expected[rule.right] = "read"
        if len(ports) != len(expected) or {p["field"]: p["access"] for p in ports} != expected:
            raise ValueError("register directions differ from equation")
        bank, zero = register_layout(ports, fields)
        immediate: tuple[OperandField, ...] = ()
        domains = mode.get("operand_domains", [])
        if rule.right not in expected:
            if domains:
                domain, = domains
                immediate = tuple(fields[name] for name in domain["fields"])
                n = sum(f.bit_width for f in immediate)
                if (domain["name"] != rule.right or domain["signed"] is not True or domain["step"] != 1
                        or not n or (domain["minimum"], domain["maximum"]) != (-(1 << (n - 1)), (1 << (n - 1)) - 1)):
                    raise ValueError("expected an unscaled signed immediate")
            else:
                immediate = (fields[rule.right],)
        elif domains:
            raise ValueError("unexpected literal on register operation")
        names = [*expected, *(f.name for f in immediate)]
        if (len(names) != len(fields) or set(names) != set(fields)
                or sum(f.bit_width for f in immediate) > rule.bits):
            raise ValueError("operands do not partition the word or exceed the lane width")
        return cls(rule, bank, zero, immediate, bool(domains))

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
        fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
        names = [p["field"] for p in ports]
        if (counts not in allowed or sum(counts) != len(ports) or "lane_operation" in mode
                or mode.get("payloads") or mode["mask_control"] != action.name.lower()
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

    def __call__(self, *operands: Operand) -> PortEffect:
        """Bind a branch, jump or status read in architectural operand order."""
        return PortEffect(self, operands)

    def taken(self, left: int, right: int, bits: int) -> bool:
        if not self.conditional:
            raise ValueError("expected a conditional transfer")
        if self in (WarpOp.EQ, WarpOp.NE):
            return (left == right) == (self == WarpOp.EQ)
        compare = WordOp.SLT if self in (WarpOp.LT, WarpOp.GE) else WordOp.SLTU
        return bool(compare.evaluate(left, right, bits)) == (self in (WarpOp.LT, WarpOp.LTU))

    @classmethod
    def read(cls, mode: Record) -> WarpOp:
        try:
            action = cls[mode["warp_operation"].upper()]
            fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
            ports = mode["register_operands"]
            register_layout(ports, fields)
            reads = 2 if action.conditional or action.spawns else int(action == cls.INDIRECT)
            writes = int(not action.conditional and not action.spawns)
            if (mode["warp_operation"] != action.name.lower() or mode["width"] % 8
                    or len(ports) != reads + writes
                    or sum(p["access"] == "read" for p in ports) != reads
                    or sum(p["access"] == "write" for p in ports) != writes
                    or any(k in mode for k in ("mask_control", "lane_operation", "local_barrier", "lane_transfer",
                                               "payloads", "scalar", "vector_operation", "vector_transfer"))):
                raise ValueError("unexpected ports or conflicting effects")
            operands = [p["field"] for p in ports]
            if operands != [key for key in fields if key in operands]:
                raise ValueError("control ports must follow operand order")
            domains = mode["operand_domains"]
            if action == cls.ACTIVE or action.spawns:
                if domains:
                    raise ValueError("unexpected control displacement")
            else:
                delta, = domains
                operands.extend(delta["fields"])
                bits = sum(fields[k].bit_width for k in delta["fields"])
                if (not 1 <= bits <= 64 or delta["signed"] is not True or delta["step"] != 1
                        or (delta["minimum"], delta["maximum"]) != (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)):
                    raise ValueError("expected a signed byte displacement")
            if len(operands) != len(fields) or set(operands) != fields.keys():
                raise ValueError("control operands must be distinct and complete")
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
    effect: str | MaskOp | WarpOp | LocalBarrier | LaneTransfer | StripTransfer | SetLength | Exchange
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
    def activate(mask: RegisterOperand) -> PortEffect:
        return PortEffect(MaskOp.SET, (mask,))

    @staticmethod
    def barrier(selector: RegisterOperand, count: RegisterOperand, *, id_shift: int,
                contexts: int = 1, slots: int | None = None, drains: tuple[str, ...] = ()) -> PortEffect:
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
