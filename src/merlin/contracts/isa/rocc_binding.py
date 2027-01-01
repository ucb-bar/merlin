"""Connect a RoCC word layout to command ports and bounded memory effects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..formulas import Formula
from ..views import Record
from .access import WindowCopies
from .effects import _record
from .rocc import Command, InstructionForm, SourceRegisters
from .traversal import Launch, Launches, ProductStages


class Fields:
    """Resolve fields from a selected register layout before emitting any expression."""

    def __init__(self, registers: SourceRegisters | Command, *, scope: str = "", operand: str = "") -> None:
        if isinstance(registers, Command):
            if registers.registers is None:
                raise ValueError(f"{registers.name}: choose one register layout")
            registers = registers.registers
        self._layout = registers
        self._scope = scope + "." if scope else ""
        self._operand = operand + "_" if operand else ""

    def __getattr__(self, field: str) -> Formula:
        return self[field]

    def __getitem__(self, field: str) -> Formula:
        origin = self._layout.locate(self._operand + field)
        return Formula.symbol(self._scope + origin.encoding.name, origin=origin)


def register_words(group: Fields) -> tuple[tuple[Formula, ...], tuple[Formula, ...]]:
    """Read a pair of source words in the order of the declared fields."""
    first, second = group._layout.rs1, group._layout.rs2
    if not first or not second:
        raise ValueError("expected two nonempty words with distinct fields")
    return tuple(group[f.name] for f in first), tuple(group[f.name] for f in second)


def register_pair(group: Fields) -> tuple[Formula, Formula]:
    """Two scalar ports carried in source register order, independent of their field names."""
    left, right = group._layout.rs1, group._layout.rs2
    if not left or not right or len(left) != 1 or len(right) != 1 or left[0].name == right[0].name:
        raise ValueError("expected distinct single-field source registers")
    return group[left[0].name], group[right[0].name]


def axis_fields(group: Fields, *names: str) -> dict[str, Formula]:
    """Select ordered axes by their encoded names without shadowing any instruction field."""
    if not names or len(set(names)) != len(names):
        raise ValueError("expected distinct register fields")
    return {name: group[name] for name in names}


@dataclass
class RoCCBinding:
    word: InstructionForm
    port: str
    extensions: str
    object_base: int
    skip_calls: tuple[str, ...]
    stop_calls: tuple[str, ...]
    memories: Mapping[str, str] | None = None
    _roles: Record = field(init=False, default_factory=dict)
    _commands: Record = field(init=False, default_factory=dict)
    _operations: Record = field(init=False, default_factory=dict)
    _limits: Record = field(init=False, default_factory=dict)
    _writes: Record = field(init=False, default_factory=dict)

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
            local_addresses={} if self.memories is None else self.word.local.bind(self.memories),
            roles=self._roles,
            command_effects=self._commands,
            operation_effects=self._operations,
            transfer_limits=self._limits,
            memory_writes=self._writes,
        )

    def products(self, controllers: dict[str, Record], stages: ProductStages, **loops: Launch) -> Record:
        """The same loop owns its issue counts, loads and stores."""
        models = Launches.bind(controllers, stages, **loops)
        commands = dict(self._commands)
        for name, rule in controllers.items():
            if name in models.loops:
                for setting in rule["configured_by"]:
                    commands.setdefault(setting, {})
        result = _record({
            **self.record(),
            "hardware_loops": models.expansions,
            "command_effects": commands,
            "memory_reads": models.reads(),
            "memory_writes": models.writes(**self._writes),
        })
        assert isinstance(result, dict)
        return result
