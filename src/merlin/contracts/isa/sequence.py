"""Declarative view of the effects of one hardware launch."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import ClassVar

from ..formulas import Formula, all_of
from ..views import Record
from .equations import Equations, LoopInputs, Scalar
from .launch_rows import RowUse
from .projections import LoadPort
from .rocc import Instruction, InstructionCatalog
from .rocc_binding import Fields, settings
from .traversal import Launch, ProductStages


class Setup:
    """Role names shared between an engine and its internal sequencer."""

    def __init__(self, *groups: Setup, **roles: str) -> None:
        bound: dict[str, str] = {}
        for group in (*(g.roles for g in groups), roles):
            for role, name in group.items():
                if (
                    not role.isidentifier()
                    or role.startswith("_")
                    or not name.isidentifier()
                ):
                    raise ValueError("expected named setup ports and commands")
                if role in bound or name in bound.values():
                    raise ValueError(
                        f"duplicate controller port or command {role}={name}"
                    )
                bound[role] = name
        self.roles: Mapping[str, str] = MappingProxyType(bound)

    def instructions(self, isa: InstructionCatalog) -> dict[str, Instruction]:
        return {role: isa[name] for role, name in self.roles.items()}


class Registers:
    """Bind by command identity even when two settings have identical field names."""

    def __init__(self, isa: InstructionCatalog, launch: str, ports: Setup | None = None) -> None:
        family = next((group for rule, group in isa.sequencers if rule.launch.name == launch), None)
        named = family.ports if family else {}
        self._guard = family.launch_guard if family else None
        if named and ports is not None:
            raise ValueError("declare setup ports once, on the ISA or on the sequence")
        ports = ports or Setup(**named)
        if not ports.roles:
            raise ValueError("expected at least one named setup port")
        if any(hasattr(type(self), key) for key in ports.roles):
            raise ValueError("setup port shadows a register method")
        fields = settings(isa, launch, *ports.roles.values())
        self._groups = dict(zip(ports.roles, fields, strict=True))
        self._slots = int(isa.controllers[launch]["slots"])

    def rows_per_slot(self, rows: int) -> int:
        """Capacity for a controller that divides a store evenly among its in-flight launches."""
        if type(rows) is not int or rows <= 0 or rows % self._slots:
            raise ValueError("expected a positive whole number of rows in each launch slot")
        return rows // self._slots

    def __getattr__(self, role: str) -> Fields:
        if role not in self._groups:
            raise AttributeError(f"unknown setup port {role}")
        return self._groups[role]


@dataclass(frozen=True, kw_only=True)
class Stage:
    """One part of a launch. Equation order is data dependence, never a timing claim."""

    equations: Equations = field(default_factory=Equations)
    counts: Mapping[str, Scalar] = field(default_factory=Equations)
    reads: Record | None = None
    writes: Record | None = None

    def __post_init__(self) -> None:
        for effect in (self.reads, self.writes):
            if effect is not None and not isinstance(effect.get("regions"), list):
                raise ValueError("expected a footprint with explicit regions")


class Schedule(ABC):
    """A sequencer samples its own setup registers. Only silicon-defined behavior belongs here.

    Keep internal command counts independent of host traffic. A command with
    no host transfer can still alter controller state. The catalog supplies
    slots and reset behavior when the launch is bound.
    """

    local_rows: ClassVar[tuple[RowUse, ...]] = ()
    product_when: ClassVar[Formula | None] = None
    command: ClassVar[str]
    setup: ClassVar[Setup | None] = None
    source: ClassVar[str]
    when: ClassVar[Formula]
    overwrites: ClassVar[Mapping[str, Scalar]]
    constants: ClassVar[Equations]

    def __init_subclass__(cls, *, command: str | None = None, source: str | None = None) -> None:
        super().__init_subclass__()
        if command is not None or source is not None:
            if not command or not command.isidentifier() or not source or not source.strip():
                raise ValueError("name the launch and the hardware that issues it together")
            cls.command, cls.source = command, source

    def __init__(self, isa: InstructionCatalog, *, products: ProductStages | None = None) -> None:
        self._isa = isa
        self._products = products
        self.registers = Registers(isa, self.command, self.setup)

    @property
    def products(self) -> ProductStages:
        if self._products is None:
            raise ValueError("sequence has no bound product stages")
        return self._products

    def issued(self, *commands: str) -> tuple[str, ...]:
        """Internal command counts use the same physical names as direct issue."""
        aliases = {name: rtl for rtl, name in self._isa.aliases.items()}
        return tuple(aliases.get(self._isa[name].name, name) for name in commands)

    def load_port(self, command: str) -> LoadPort:
        """Resolve an explicit load's pitch and retained fields inside a sequencer."""
        return LoadPort.resolve(self._isa, command)

    def load_ports(self, *commands: str) -> tuple[LoadPort, ...]:
        return tuple(self.load_port(command) for command in commands)

    @abstractmethod
    def schedule(self, registers: Registers) -> tuple[LoopInputs, Stage | tuple[Stage, ...]]:
        """Sample this launch's registers and issue its stages in dependency order."""

    def expand(self) -> Launch:
        if not self.source or not isinstance(self.when, Formula):
            raise ValueError("expected a sourced sequence and a symbolic launch guard")
        inputs, sequence = self.schedule(self.registers)
        stages = (sequence,) if isinstance(sequence, Stage) else sequence
        # Never flatten different guards or silently turn an omitted effect into no traffic.
        reads = [s.reads for s in stages if s.reads is not None]
        writes = [s.writes for s in stages if s.writes is not None]
        if len(reads) != 1 or len(writes) != 1:
            raise ValueError(
                "declare exactly one read and one write footprint per launch"
            )
        when, rows = self.when, self.local_rows
        read, write = reads[0], writes[0]
        guard = self.registers._guard
        if guard is not None:
            def checked(condition: Formula | None) -> Formula:
                return guard if condition is None else all_of(guard, condition)

            when = checked(when)
            rows = tuple(replace(use, requires=checked(use.requires)) for use in rows)
            read = {**read, "requires": checked(read.get("requires"))}
            write = {**write, "requires": checked(write.get("requires"))}
        return Launch(
            source=self.source, local_rows=rows, product_when=self.product_when,
            inputs=inputs,
            constants=dict(self.constants),
            equations=(Equations(*(s.equations for s in stages)),),
            when=when,
            counts=Equations(*(s.counts for s in stages)),
            overwrites=dict(self.overwrites),
            reads=read, writes=write,
        )


class Sequencer(Schedule):
    """Separate input binding and issue when the two use different register groups."""

    @abstractmethod
    def inputs(self) -> LoopInputs: ...

    @abstractmethod
    def stages(self) -> Stage | tuple[Stage, ...]: ...

    def schedule(self, registers: Registers) -> tuple[LoopInputs, Stage | tuple[Stage, ...]]:
        return self.inputs(), self.stages()


class Sequence(Sequencer):
    """Single-stage form with independent equation and effect methods."""

    counts: ClassVar[Mapping[str, Scalar]]

    @abstractmethod
    def equations(self) -> Equations: ...

    @abstractmethod
    def reads(self) -> Record: ...

    @abstractmethod
    def writes(self) -> Record: ...

    def stages(self) -> tuple[Stage, ...]:
        return (
            Stage(
                equations=self.equations(),
                counts=self.counts,
                reads=self.reads(),
                writes=self.writes(),
            ),
        )


def invalidates(*updates: tuple[Formula, Scalar]) -> Mapping[str, Scalar]:
    """Controller-owned settings that must be refreshed after the launch."""
    rules: dict[str, Scalar] = {}
    for path, condition in updates:
        key = str(path)
        if key in rules or not all(part.isidentifier() for part in key.split(".")):
            raise ValueError(f"invalid or repeated setting {key}")
        if not isinstance(condition, Formula) and not (
            type(condition) is int and condition in (0, 1)
        ):
            raise TypeError("expected an invalidation predicate")
        rules[key] = condition
    return MappingProxyType(rules)
