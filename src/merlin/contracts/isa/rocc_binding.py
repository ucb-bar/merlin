"""Connect a RoCC word layout to command ports and bounded memory effects."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..formulas import Formula
from ..hardware.configuration import BankedMemory
from ..views import Record
from .access import WindowCopies
from .effects import _record
from .rocc import Command, InstructionCatalog, InstructionForm, SourceRegisters
from .traversal import Launches, ProductLoop, ProductStages


class Fields:
    """Resolve fields from a selected register layout before emitting any expression."""

    def __init__(self, registers: SourceRegisters | Command, *, scope: str = "", operand: str = "") -> None:
        if isinstance(registers, Command):
            if registers.registers is None:
                raise ValueError(f"{registers.name}: choose one register layout")
            registers = registers.registers
        self._aliases = dict(registers.aliases)
        self._words = registers.rs1 or (), registers.rs2 or ()
        self._fields = {item.name for item in registers.fields}
        self._prefix = (scope + "." if scope else "") + (operand + "_" if operand else "")
        self._operand = operand

    @classmethod
    def bank(cls, registers: SourceRegisters) -> Fields:
        """Each load context gets its own value when the binding is resolved."""
        return cls(registers, scope="{bank}")

    def __getattr__(self, field: str) -> Formula:
        return self[field]

    def __getitem__(self, field: str) -> Formula:
        field = self._aliases.get(field, field)
        name = f"{self._operand}_{field}" if self._operand else field
        if name not in self._fields:
            raise ValueError(f"{name}: no such field in the bound layout")
        return Formula.symbol(self._prefix + field)


def register_words(group: Fields) -> tuple[tuple[Formula, ...], tuple[Formula, ...]]:
    """Read a pair of source words in the order of the declared fields."""
    first, second = group._words
    if not first or not second or len(group._fields) != len(first) + len(second):
        raise ValueError("expected two nonempty words with distinct fields")
    return tuple(group[f.name] for f in first), tuple(group[f.name] for f in second)


def register_pair(group: Fields) -> tuple[Formula, Formula]:
    """Two scalar ports carried in source register order, independent of their field names."""
    left, right = group._words
    if len(left) != 1 or len(right) != 1 or left[0].name == right[0].name:
        raise ValueError("expected distinct single-field source registers")
    return group[left[0].name], group[right[0].name]


def axis_fields(group: Fields, *names: str) -> dict[str, Formula]:
    """Select ordered axes by their encoded names without shadowing any instruction field."""
    if not names or len(set(names)) != len(names):
        raise ValueError("expected distinct register fields")
    return {name: group[name] for name in names}


def settings(isa: InstructionCatalog, launch: str, *commands: str) -> tuple[Fields, ...]:
    """The checked register groups sampled by a launch, in the declaration's order by default."""
    rule = isa.controllers.get(launch)
    if not rule or rule["kind"] != "launch":
        raise ValueError(f"{launch} is not a sequencer launch")
    members = rule["configured_by"]
    selected = commands or tuple(members)
    if len(set(selected)) != len(selected) or set(selected) - set(members):
        raise ValueError(f"expected distinct setup commands of {launch}")
    groups = []
    physical = {name: rtl for rtl, name in isa.aliases.items()}
    for name in selected:
        forms = isa[name].payloads
        if len(forms) != 1:
            raise ValueError(f"{name} requires an explicit payload selection")
        groups.append(Fields(forms[0].registers, scope=physical.get(name, name)))
    return tuple(groups)


@dataclass
class RoCCBinding:
    word: InstructionForm
    port: str
    extensions: str
    object_base: int
    skip_calls: tuple[str, ...]
    stop_calls: tuple[str, ...]
    _addresses: Record = field(init=False, default_factory=dict)
    _roles: Record = field(init=False, default_factory=dict)
    _commands: Record = field(init=False, default_factory=dict)
    _operations: Record = field(init=False, default_factory=dict)
    _limits: Record = field(init=False, default_factory=dict)
    _writes: Record = field(init=False, default_factory=dict)

    def local_addresses(self, memories: dict[str, BankedMemory], *, row: str, select: str, garbage: str | dict[str, int]) -> None:
        self._addresses = dict(
            row=row,
            select=select,
            garbage=garbage,
            memories=[[name, memory.rtl] for name, memory in memories.items()],
        )

    def roles(self, **groups: tuple[str, ...]) -> None:
        for role, names in groups.items():
            if isinstance(names, str) or not names:
                raise ValueError(f"{role} requires a sequence of command names")
            self._roles[role] = list(names)

    def command(self, name: str, *, requires: Formula, reads: tuple[str | Record, ...] = ()) -> None:
        if name in self._commands:
            raise ValueError(f"duplicate command effect for {name}")
        self._commands[name] = dict(requires=str(requires))
        if reads:
            self._commands[name]["reads"] = list(reads)

    def operation(self, name: str, *, requires: Formula, extra_reads: tuple[str, ...] = ()) -> None:
        if name in self._operations:
            raise ValueError(f"duplicate operation effect for {name}")
        self._operations[name] = dict(requires=str(requires), extra_reads=list(extra_reads))

    def transfer(self, name: str, *, requires: Formula, address_bits: Formula, broadcast_zero_stride: bool,
                 accumulate_when: Formula, copy_when: Formula, copy_fields: tuple[Formula, ...],
                 host_requires: Formula | None = None, window: tuple[WindowCopies, Formula] | None = None) -> None:
        if name in self._limits:
            raise ValueError(f"duplicate transfer limit for {name}")
        self._limits[name] = dict(
            requires=str(requires),
            host_requires=str(requires if host_requires is None else host_requires),
            address_bits=str(address_bits),
            broadcast_zero_stride=broadcast_zero_stride,
            accumulate_when=str(accumulate_when), copy_when=str(copy_when),
            copy_fields=[str(item) for item in copy_fields],
        )

        if window is not None:
            shape, count = window
            self._limits[name]["window"] = {"partitions": shape.partitions, "count": str(count)}

    def write_rows(self, name: str, *, when: Formula, requires: Formula, rows: Formula, row_bytes: Formula,
                   formats: tuple[tuple[Formula | None, str], ...]) -> None:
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

    def interface(self) -> Record:
        selector = self.word.selector
        return dict(
            machine=dict(
                object_base=self.object_base, pc_unit="byte", delay_slots=0, extensions=self.extensions
            ),
            commands=dict(catalog=f"command.{self.port}_inst_funct", field=[selector.offset, selector.width]),
            sources={reg: f"{self.port}_{reg}" for reg in ("rs1", "rs2")},
            skip_calls=list(self.skip_calls),
            stop_calls=list(self.stop_calls),
        )

    def record(self) -> Record:
        return dict(
            schema="merlin.isa_effects.v1",
            spec=dict(path=".", host_registers="host_gpr"),
            **self.interface(),
            local_addresses=self._addresses,
            roles=self._roles,
            command_effects=self._commands,
            operation_effects=self._operations,
            transfer_limits=self._limits,
            memory_writes=self._writes,
        )

    def products(self, controllers: dict[str, Record], stages: ProductStages, **loops: ProductLoop) -> Record:
        """The same loop owns its issue counts, loads and stores."""
        launches = {key: rule for key, rule in controllers.items() if rule["kind"] == "launch"}
        counts = Launches.bind(controllers, stages, **loops).expansions
        transfers = {key: (loop.reads, loop.writes) for key, loop in loops.items()}
        result: Record = self.with_loops(controllers=launches, counts=counts, transfers=transfers)
        return result

    def with_loops(self, *, controllers: Record, counts: Record, transfers: dict[str, tuple[Record, Record]]) -> Record:
        """Bind each sequencer to its expansion and both directions of memory traffic."""
        if controllers.keys() != counts.keys() or controllers.keys() != transfers.keys():
            raise ValueError("loop controllers, issue counts and transfer declarations must agree")
        doc = self.record()
        commands = dict(self._commands)
        writes = dict(self._writes)
        reads = {}
        for name, rule in controllers.items():
            for setting in rule["configured_by"]:
                commands.setdefault(setting, {})
            if name in writes:
                raise ValueError(f"duplicate memory write for {name}")
            reads[name], writes[name] = transfers[name]
        result = _record(dict(doc, hardware_loops=counts, command_effects=commands,
                              memory_reads=reads, memory_writes=writes))
        assert isinstance(result, dict)
        return result
