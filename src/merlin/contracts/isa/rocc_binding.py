"""Connect a RoCC word layout to command ports and bounded memory effects."""

import ast
from dataclasses import dataclass, field

from .rocc import InstructionForm


@dataclass(frozen=True, eq=False)
class Formula:
    """Build an expression for the existing checked effect evaluator."""

    node: ast.expr

    @classmethod
    def symbol(cls, name):
        root, *attrs = name.split(".")
        if (root != "{bank}" and not root.isidentifier()) or not all(part.isidentifier() for part in attrs):
            raise ValueError(f"invalid effect symbol {name!r}")
        node = ast.Name(id=root, ctx=ast.Load())
        for attr in attrs:
            node = ast.Attribute(value=node, attr=attr, ctx=ast.Load())
        return cls(node)

    def __bool__(self):
        raise TypeError("use all_of() and negate() for symbolic conditions")

    def __str__(self):
        # Emit flat conjunctions for the portable effect record.
        if isinstance(self.node, ast.BoolOp) and isinstance(self.node.op, ast.And):
            return " and ".join(map(ast.unparse, self.node.values))
        return ast.unparse(self.node)

    def _binary(self, op, other):
        return Formula(ast.BinOp(self.node, op, _node(other)))

    def _compare(self, op, other):
        return Formula(ast.Compare(self.node, [op], [_node(other)]))

    def __eq__(self, other):
        return self._compare(ast.Eq(), other)

    def __le__(self, other):
        return self._compare(ast.LtE(), other)

    def __gt__(self, other):
        return self._compare(ast.Gt(), other)

    def __add__(self, other):
        return self._binary(ast.Add(), other)

    def __sub__(self, other):
        return self._binary(ast.Sub(), other)

    def __mul__(self, other):
        return self._binary(ast.Mult(), other)

    def __floordiv__(self, other):
        return self._binary(ast.FloorDiv(), other)

    def __mod__(self, other):
        return self._binary(ast.Mod(), other)


def _node(value):
    if isinstance(value, Formula):
        return value.node
    if type(value) is int:
        return ast.Constant(value)
    raise TypeError("an effect operand must be a named field or integer")


def all_of(*values):
    if len(values) < 2:
        raise ValueError("a conjunction needs at least two conditions")
    return Formula(ast.BoolOp(ast.And(), [_node(v) for v in values]))


def negate(value):
    return Formula(ast.UnaryOp(ast.Not(), _node(value)))


class Fields:
    """Resolve fields from a selected register layout before emitting any expression."""

    def __init__(self, registers, *, scope="", operand=""):
        self._fields = {item.name for layout in (registers.rs1, registers.rs2) for item in layout or ()}
        self._prefix = (scope + "." if scope else "") + (operand + "_" if operand else "")
        self._operand = operand

    @classmethod
    def bank(cls, registers):
        """Each load context gets its own value when the binding is resolved."""
        return cls(registers, scope="{bank}")

    def __getattr__(self, field):
        name = f"{self._operand}_{field}" if self._operand else field
        if name not in self._fields:
            raise ValueError(f"{name}: no such field in the bound layout")
        return Formula.symbol(self._prefix + field)


@dataclass
class RoCCBinding:
    word: InstructionForm
    port: str
    extensions: str
    object_base: int
    skip_calls: tuple[str, ...]
    stop_calls: tuple[str, ...]
    _addresses: dict = field(init=False, default_factory=dict)
    _roles: dict = field(init=False, default_factory=dict)
    _commands: dict = field(init=False, default_factory=dict)
    _operations: dict = field(init=False, default_factory=dict)
    _limits: dict = field(init=False, default_factory=dict)
    _writes: dict = field(init=False, default_factory=dict)

    def local_addresses(self, memories, *, row, select, garbage):
        self._addresses = dict(
            row=row,
            select=select,
            garbage=garbage,
            memories=[[name, memory.rtl] for name, memory in memories.items()],
        )

    def roles(self, **groups):
        for role, names in groups.items():
            if isinstance(names, str) or not names:
                raise ValueError(f"{role} requires a sequence of command names")
            self._roles[role] = list(names)

    def command(self, name, *, requires, reads=()):
        if name in self._commands:
            raise ValueError(f"duplicate command effect for {name}")
        self._commands[name] = dict(requires=str(requires))
        if reads:
            self._commands[name]["reads"] = list(reads)

    def operation(self, name, *, requires, extra_reads=()):
        if name in self._operations:
            raise ValueError(f"duplicate operation effect for {name}")
        self._operations[name] = dict(requires=str(requires), extra_reads=list(extra_reads))

    def transfer(self, name, *, requires, address_bits, broadcast_zero_stride, copy_when, copy_fields):
        if name in self._limits:
            raise ValueError(f"duplicate transfer limit for {name}")
        self._limits[name] = dict(
            requires=str(requires),
            address_bits=str(address_bits),
            broadcast_zero_stride=broadcast_zero_stride,
            copy_when=str(copy_when),
            copy_fields=[str(item) for item in copy_fields],
        )

    def write_rows(self, name, *, when, requires, rows, row_bytes, formats):
        """A row write has ordered format guards followed by one default."""
        if name in self._writes:
            raise ValueError(f"duplicate memory write for {name}")
        if not formats or formats[-1][0] is not None or any(guard is None for guard, _ in formats[:-1]):
            raise ValueError("row formats require exactly one final default")
        widths = [dict(when=str(guard), format=fmt) for guard, fmt in formats[:-1]]
        widths.append(dict(format=formats[-1][1]))
        region = dict(
            name="rows", when=str(when), requires=str(requires), rows=str(rows), row_bytes=str(row_bytes)
        )
        self._writes[name] = dict(element_bytes=widths, regions=[region])

    def record(self):
        selector = self.word.selector
        return dict(
            schema="merlin.isa_effects.v1",
            spec=dict(path=".", host_registers="host_gpr"),
            machine=dict(
                object_base=self.object_base, pc_unit="byte", delay_slots=0, extensions=self.extensions
            ),
            commands=dict(catalog=f"command.{self.port}_inst_funct", field=[selector.offset, selector.width]),
            sources={reg: f"{self.port}_{reg}" for reg in ("rs1", "rs2")},
            skip_calls=list(self.skip_calls),
            stop_calls=list(self.stop_calls),
            local_addresses=self._addresses,
            roles=self._roles,
            command_effects=self._commands,
            operation_effects=self._operations,
            transfer_limits=self._limits,
            memory_writes=self._writes,
        )
