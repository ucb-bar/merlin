"""Instruction bindings for a scalable vector engine with a live length and mode."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, TypeAlias

from ..hardware.families import read_family
from ..hardware.lanes import ScalableVector
from ..numerics.words import Extend, Saturating, WordOp
from ..views import Record
from .fields import OperandField
from .lane_ops import PortEffect, RegisterPorts, register_layout
from .vector_memory import TransferBinding

if TYPE_CHECKING:
    from .rv32 import RegisterOperand


class FloatOp(StrEnum):
    """Binary32/64 with live rounding, accrued exceptions and tininess after rounding."""

    ADD = "add"
    SUB = "sub"
    MUL = "mul"


@dataclass(frozen=True)
class Fold:
    """Seed the reduction from element zero of a separate register."""

    operation: WordOp

    def __post_init__(self) -> None:
        if not isinstance(self.operation, WordOp):
            raise TypeError("expected an integer reduction operator")


Operation: TypeAlias = WordOp | Saturating | Extend | Fold | FloatOp


@dataclass(frozen=True)
class LaneExpression:
    """One hardware operation and its ordered register reads."""
    operation: Operation
    sources: tuple[RegisterOperand, ...]

    def saturate(self, *, signed: bool) -> LaneExpression:
        if not isinstance(self.operation, WordOp):
            raise TypeError("saturation requires integer arithmetic")
        return LaneExpression(Saturating(self.operation, signed), self.sources)


@dataclass(frozen=True)
class LaneWrite:
    destination: RegisterOperand
    value: LaneExpression

    def bind(self, registers: tuple[RegisterOperand, ...]) -> Operation:
        """MapLanes evaluates in read-port order. Reject any different equation."""
        reads = tuple(port for port in registers if port.access == "read")
        writes = tuple(port for port in registers if port.access == "write")
        if writes != (self.destination,) or reads != self.value.sources or len(reads) + 1 != len(registers):
            raise ValueError("lane equation disagrees with encoded destination or source order")
        return self.value.operation


@dataclass(frozen=True)
class Lane:
    """One active element of a register operand, at the current element width."""
    port: RegisterOperand

    def write(self, value: LaneExpression) -> LaneWrite:
        return LaneWrite(self.port, value)

    def apply(self, op: WordOp | FloatOp, other: Lane) -> LaneExpression:
        return LaneExpression(op, (self.port, other.port))

    def minimum(self, other: Lane, *, signed: bool) -> LaneExpression:
        return self.apply(WordOp.MIN if signed else WordOp.MINU, other)

    def maximum(self, other: Lane, *, signed: bool) -> LaneExpression:
        return self.apply(WordOp.MAX if signed else WordOp.MAXU, other)

    def shift_right(self, other: Lane, *, signed: bool) -> LaneExpression:
        return self.apply(WordOp.SRA if signed else WordOp.SRL, other)

    def fold(self, op: WordOp, *, seed: Lane) -> LaneExpression:
        return LaneExpression(Fold(op), (self.port, seed.port))

    def extend(self, factor: int, *, signed: bool) -> LaneExpression:
        return LaneExpression(Extend(factor, signed), (self.port,))

    def __add__(self, other: Lane) -> LaneExpression:
        return self.apply(WordOp.ADD, other)

    def __sub__(self, other: Lane) -> LaneExpression:
        return self.apply(WordOp.SUB, other)

    def __mul__(self, other: Lane) -> LaneExpression:
        return self.apply(WordOp.MUL, other)

    def __and__(self, other: Lane) -> LaneExpression:
        return self.apply(WordOp.AND, other)

    def __or__(self, other: Lane) -> LaneExpression:
        return self.apply(WordOp.OR, other)

    def __xor__(self, other: Lane) -> LaneExpression:
        return self.apply(WordOp.XOR, other)

    def __lshift__(self, other: Lane) -> LaneExpression:
        return self.apply(WordOp.SLL, other)


@dataclass(frozen=True)
class SetLength:
    """The requested element count and type are register reads or inline fields.

    A zero-register request selects maximum capacity, unless the destination is
    also the zero register. In that case retain VL at unchanged capacity.
    """

    request: str
    mode: str

    def __post_init__(self) -> None:
        names = self.request, self.mode
        if not all(isinstance(key, str) and key.isidentifier() for key in names) or self.request == self.mode:
            raise ValueError("expected distinct request and vector mode fields")

    def record(self) -> Record:
        return {"kind": "set_length", "request": self.request, "mode": self.mode}

    @property
    def description(self) -> str:
        return "Set vector mode and active length, clear the restart index and return the selected length."


def set_length(
    destination: RegisterOperand,
    request: RegisterOperand | OperandField,
    mode: RegisterOperand | OperandField,
) -> PortEffect:
    """Write the selected length. Each input may be an immediate or a scalar register."""
    from .rv32 import RegisterOperand

    if not isinstance(destination, RegisterOperand) or destination.access != "write" or not destination.hardwired_zero:
        raise ValueError("vector length needs a zero-aware scalar destination")
    for source in (request, mode):
        if isinstance(source, OperandField):
            continue
        if (not isinstance(source, RegisterOperand) or source.access != "read"
                or source.register_file != destination.register_file or not source.hardwired_zero):
            raise ValueError("expected an immediate or a read from the same scalar bank")
    return PortEffect(SetLength(request.name, mode.name), (destination, request, mode))


@dataclass(frozen=True)
class MapLanes:
    """Apply a word function in register read order. A set bypass bit suppresses predication."""

    operation: Operation
    bypass: str

    def record(self) -> Record:
        op = self.operation
        function: Record
        if isinstance(op, Extend):
            function = {"extend": op.factor, "signed": op.signed}
        elif isinstance(op, Saturating):
            function = {"clamp": op.operation.value, "signed": op.signed}
        elif isinstance(op, Fold):
            function = {"fold": op.operation.value}
        elif isinstance(op, FloatOp):
            function = {"float": op.value, "widths": [32, 64], "rounding": "dynamic",
                        "tininess": "after_rounding", "exceptions": "accrue_active_lanes"}
        elif isinstance(op, WordOp):
            function = {"word": op.value}
        else:
            raise TypeError("expected a typed lane operation")
        return {"kind": "map", "function": function, "bypass": self.bypass}

    @property
    def description(self) -> str:
        op = self.operation
        if isinstance(op, Fold):
            return f"Reduce active lanes by {op.operation.value} into element zero of one register."
        if isinstance(op, FloatOp):
            return f"Apply floating {op.value} in binary32 or binary64 with live rounding."
        if isinstance(op, Extend):
            text = f"{'sign' if op.signed else 'zero'} extension by {op.factor}"
        elif isinstance(op, Saturating):
            text = f"saturating {'signed' if op.signed else 'unsigned'} {op.operation.value}"
        else:
            text = op.value
        return f"Apply {text} to each active vector element."


@dataclass(frozen=True)
class VectorBinding:
    rule: SetLength | MapLanes
    ports: RegisterPorts
    fields: dict[str, OperandField]

    @classmethod
    def read(cls, mode: Record) -> VectorBinding:
        try:
            return cls._bind(mode)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"{mode['id']}: invalid vector operation ({error})") from error

    @classmethod
    def _bind(cls, mode: Record) -> VectorBinding:
        if mode.get("payloads") or mode.get("operand_domains") or any(
                k in mode for k in ("mask_control", "lane_operation", "scalar")):
            raise ValueError("vector forms need direct, unambiguous fields")
        row = mode["vector_operation"]
        fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
        registers = mode["register_operands"]
        bank, zero = register_layout(registers, fields)
        inputs = tuple(p["field"] for p in registers if p["access"] == "read")
        destination, = (p["field"] for p in registers if p["access"] == "write")
        if len({*inputs, destination}) != len(registers):
            raise ValueError("expected distinct read ports and one output")
        ports = RegisterPorts(inputs, destination, bank, zero)
        rule: SetLength | MapLanes
        if row["kind"] == "set_length":
            rule = SetLength(row["request"], row["mode"])
            if (not zero or len(fields) != 3 or {rule.request, rule.mode, destination} != fields.keys()):
                raise ValueError("expected a count, type and zero-aware scalar destination")
        elif row["kind"] == "map":
            function = row["function"]
            op: Operation
            if "fold" in function:
                op = Fold(WordOp(function["fold"]))
            elif "float" in function:
                op = FloatOp(function["float"])
            elif "extend" in function:
                op = Extend(function["extend"], function["signed"])
            elif "clamp" in function:
                op = Saturating(WordOp(function["clamp"]), function["signed"])
            else:
                op = WordOp(function["word"])
            rule = MapLanes(op, row["bypass"])
            if (zero or len(inputs) != (1 if isinstance(op, Extend) else 2)
                    or len(fields) != len(registers) + 1 or fields[rule.bypass].bit_width != 1
                    or {*inputs, destination, rule.bypass} != fields.keys()):
                raise ValueError("expected vector register ports and a predicate bypass bit")
        else:
            raise ValueError("unknown vector effect")
        if row != rule.record():
            raise ValueError("unexpected vector operation fields")
        return cls(rule, ports, fields)


def vector_engine(software: Record) -> ScalableVector:
    """Select one explicitly configured vector engine, independently of fixed-width units."""
    families = software.get("dataflow", {}).get("families", {})
    engines = [f for row in families.values()
               if isinstance(f := read_family(row), ScalableVector) and f.control]
    if len(engines) != 1:
        raise ValueError("vector commands require one scalable engine with a control layout")
    return engines[0]


def validate_vector_modes(isa: Record, software: Record) -> None:
    modes = [m for m in isa["instructions"] if "vector_operation" in m]
    transfers = [m for m in isa["instructions"] if "vector_transfer" in m]
    if not modes and not transfers:
        return
    engine = vector_engine(software)
    control = engine.control
    assert control is not None
    if control.bits >= isa["xlen"]:
        raise ValueError("vector mode overlaps the illegal-mode flag")
    scalar, vector = set(), set()
    for mode in modes:
        binding = VectorBinding.read(mode)
        if isinstance(rule := binding.rule, SetLength):
            scalar.add(binding.ports.register_file)
            if rule.mode not in binding.ports.sources and binding.fields[rule.mode].bit_width < control.bits:
                raise ValueError(f"{mode['id']}: truncated inline vector mode")
        else:
            vector.add(binding.ports.register_file)
            for key in (*binding.ports.sources, binding.ports.destination):
                if binding.fields[key].domain(xlen=isa["xlen"]).stop > engine.registers:
                    raise ValueError(f"{mode['id']}: vector register field exceeds the bank")
    for mode in transfers:
        transfer = TransferBinding.read(mode)
        vector.add(transfer.vector_file)
        scalar.add(transfer.scalar_file)
        groups = [transfer.registers]
        if transfer.rule.ordered_index:
            groups.append(transfer.rule.ordered_index)
        if (any(transfer.fields[key].domain(xlen=isa["xlen"]).stop > engine.registers for key in groups)
                or transfer.rule.max_registers > engine.registers
                or not control.minimum_bits <= transfer.rule.element_bits <= control.maximum_bits):
            raise ValueError(f"{mode['id']}: incompatible register limit or element width")
    if len(vector) > 1 or len(scalar) > 1 or scalar & vector:
        raise ValueError("expected distinct scalar and vector banks with consistent operand bindings")
