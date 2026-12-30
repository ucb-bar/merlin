"""Hardware declarations and their projections into the public programming and command views."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import cached_property
from typing import Generic, Protocol

from .dataflow import Dataflow, Engine
from .hardware.completion import WritebackPool
from .hardware.configuration import BankedMemory
from .hardware.lanes import SIMD, Vector
from .hardware.bank_ports import BankPort
from .hardware.ports import RowPorts
from .hardware.profile import Selection
from .hardware.schedule import Resource
from .isa import rocc, rv32
from .isa.effects import binding, footprint
from .isa.equations import Transfer
from .isa.lane_memory import AccessBinding
from .isa.pipeline import Pipeline
from .kernels import Kernel
from .numerics.declarations import BinaryFloat
from .numerics.lanes import LaneOps
from .programming import (
    PRODUCT_INDEXING,
    AddressSpace,
    CatalogT,
    ConfigT,
    MatrixCapability,
    MatrixOperands,
    Memory,
    Move,
    Mover,
    RowTransfer,
    Software,
    SoftwareTarget,
    Step,
    fenced_queues,
    reservation_station,
    tagged_dma,
)
from .views import Record


def result(
    readout: BinaryFloat, application: BinaryFloat, *, conversion: str | None = None
) -> Record:
    """The device format and its application-visible representation."""
    return {
        "readout": {"dtype": readout.name, "bits": readout.bits},
        "application": {"dtype": application.name, "bits": application.bits},
        **({"conversion": conversion} if conversion else {}),
    }


@dataclass(frozen=True)
class Storage:
    memories: tuple[Memory, ...]
    managed: dict[str, BankedMemory] = field(default_factory=dict)
    spaces: dict[str, AddressSpace] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [memory.name for memory in self.memories]
        if len(names) != len(set(names)) or set(names) & self.managed.keys():
            raise ValueError("storage names must be unique")

    @classmethod
    def registers(cls, kernels: Iterable[Kernel], *, bits: int) -> Storage:
        """One logical view per format and port. Views can alias at issue time."""
        if type(bits) is not int or bits < 8 or bits % 8:
            raise ValueError("register width must be a positive whole number of bytes")
        views: dict[str, Memory] = {}
        for kernel in kernels:
            if not kernel.registers:
                raise ValueError(f"{kernel.name}: expected a register binding")
            eq = kernel.equation
            ports = (*eq.inputs, eq.output.tensor)
            for name, tensor in zip((*kernel.inputs, kernel.output), ports, strict=True):
                lanes, = tensor.shape
                size = lanes * (bits // 8)
                view = Memory(name, size, size, lanes, tensor.dtype)
                if views.setdefault(name, view) != view:
                    raise ValueError(f"inconsistent register view {name}")
        return cls(tuple(views.values()))

    def __getitem__(self, name: str) -> Memory:
        for memory in self.memories:
            if memory.name == name:
                return memory
        raise KeyError(name)


@dataclass(frozen=True)
class Transfers:
    movers: tuple[Mover, ...]
    moves: dict[str, Move] = field(default_factory=dict)
    cycles: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len({m.name for m in self.movers}) != len(self.movers):
            raise ValueError("duplicate mover")
        if any(type(count) is not int or count < 1 for count in self.cycles.values()):
            raise ValueError("transfer occupancy must be a positive cycle count")


@dataclass(frozen=True)
class VectorUnit:
    mappings: dict[str, Record]
    references: dict[str, Record] = field(default_factory=dict)
    auxiliary: tuple[str, ...] = ()
    execution: Vector | None = None

    @classmethod
    def local(cls, storage: Memory, *names: str) -> VectorUnit:
        return cls(
            {name: {"semantics": name, "storage": storage.name} for name in names}
        )

    @classmethod
    def lanes(
        cls,
        ops: LaneOps,
        *,
        width: int,
        rows: int,
        simd: SIMD | None = None,
        math: Record,
        equations: Iterable[Callable[..., None]],
        internal: tuple[str, ...] = (),
        auxiliary: tuple[str, ...] = (),
        **composites: rv32.Instruction,
    ) -> VectorUnit:
        """Export all direct mathematical rules except explicitly internal operations."""
        if set(internal) - ops.rules.keys() or set(ops.rules) - math.keys():
            raise ValueError("unknown vector rule or missing arithmetic")
        for name, instruction in composites.items():
            if name not in math or ops.isa[instruction.name] is not instruction:
                raise ValueError(f"unbound composite {name}")
        rules = [name for name in math if name in ops.rules and name not in internal]
        mappings = ops.mappings(
            *rules, width=width, rows=rows, **{k: v.name for k, v in composites.items()}
        )
        if set(auxiliary) - mappings.keys():
            raise ValueError("unknown auxiliary mapping")
        return cls(mappings, ops.references(equations), auxiliary, Vector(width, simd))

    def engine(self, name: str) -> Engine:
        return Engine(
            name, tuple(rule for rule in self.mappings if rule not in self.auxiliary), self.execution
        )


@dataclass(frozen=True, kw_only=True)
class MatrixEngine:
    """A hardware sequencer can sample different state for different numerical modes."""

    isa: rocc.InstructionCatalog
    launch: rocc.Instruction
    operands: MatrixOperands
    result: Record
    state: dict[str, rocc.Instruction]
    settings: dict[str, rocc.Instruction]

    def _names(self, commands: dict[str, rocc.Instruction]) -> dict[str, str]:
        for op in commands.values():
            if self.isa[op.name] is not op:
                raise ValueError(f"{op.name} belongs to a different catalog")
        return {key: command.name for key, command in commands.items()}

    def bind(
        self,
        name: str,
        tile: tuple[int, int, int],
        *,
        math: str,
        retained: tuple[str, ...] = (),
        state: dict[str, rocc.Instruction] | None = None,
        settings: dict[str, rocc.Instruction] | None = None,
    ) -> MatrixCapability:
        if self.isa[self.launch.name] is not self.launch:
            raise ValueError("foreign launch instruction")
        if (
            self.state.keys() & (state or {}).keys()
            or self.settings.keys() & (settings or {}).keys()
        ):
            raise ValueError("mode overrides a shared controller input")
        inputs = self.isa.launch_inputs(
            self.launch.name,
            state=self._names(self.state | (state or {})),
            **self._names((settings or {}) | self.settings),
        )
        return MatrixCapability(
            name,
            tile,
            self.operands,
            math,
            self.result,
            retained=retained,
            loop=inputs,
            indexing=PRODUCT_INDEXING,
        )


@dataclass(frozen=True)
class Compute:
    matrix: tuple[MatrixCapability, ...] = ()
    vector: VectorUnit = field(default_factory=lambda: VectorUnit({}))
    readouts: dict[str, Record] = field(default_factory=dict)

    indexed: tuple[Kernel, ...] = ()

    def __post_init__(self) -> None:
        if len({m.name for m in self.indexed}) != len(self.indexed):
            raise ValueError("duplicate indexed mapping")
        if len({m.name for m in self.matrix}) != len(self.matrix):
            raise ValueError("duplicate matrix mapping")


@dataclass(frozen=True)
class Halt:
    byte_offset: int
    mask: int
    read: str

    def __post_init__(self) -> None:
        if self.byte_offset < 0 or self.mask < 1 or not self.read:
            raise ValueError("expected a readable halt bit")


class StoreUpdates:
    """Host commands that write state read by the store path, optionally guarded by field constants."""

    def __init__(self, **writers: Step | tuple[Step, ...]) -> None:
        self.states = {name: steps if isinstance(steps, tuple) else (steps,) for name, steps in writers.items()}
        if not self.states or any(not name.isidentifier() or not steps for name, steps in self.states.items()):
            raise ValueError("expected a named store state and at least one writer")

    def bind(self, isa: rocc.InstructionCatalog) -> Record:
        def writer(step: Step) -> Record:
            op = step.instruction
            if not isinstance(op, rocc.Instruction) or isa[op.name] is not op:
                raise ValueError("store writer belongs to another catalog")
            form = next((p for p in op.payloads if p.name == step.form), None)
            if form is None or form.availability in ("reserved", "disabled"):
                raise ValueError(f"unavailable store writer {op.name}.{step.form}")
            for key, value in step.controls.items():
                f = form.registers[key]
                if not f.accepts(value, xlen=op.form.xlen):
                    raise ValueError(f"invalid store writer guard {key}={value}")
            return {"instruction": op.name, "form": form.name, "when": dict(step.controls)}

        return {name: [writer(step) for step in steps] for name, steps in self.states.items()}


@dataclass(frozen=True)
class IssueSelectors:
    """Independent queue selectors can each grant at most one request per arbitration cycle.
    A grant still requires satisfied dependencies, downstream readiness and resource capacity.
    """

    queues: tuple[str, ...]
    source: str

    def __post_init__(self) -> None:
        if not self.source.strip() or len(self.queues) < 2 or len(set(self.queues)) != len(self.queues):
            raise ValueError("expected a source and distinct independent issue queues")
        if not all(q.isidentifier() for q in self.queues):
            raise ValueError("expected named issue queues")

    @property
    def resources(self) -> tuple[Resource, ...]:
        return tuple(Resource(f"issue.{q}") for q in self.queues)


class RowEvent(Enum):
    """The reservation tag retires at a local event. Host visibility remains separate."""

    WRITTEN = "local rows written"
    DISPATCHED = "local rows dispatched"


@dataclass(frozen=True)
class Execution:
    protocol: Record
    issue_period: int | None = None
    extensions: tuple[str, ...] = ()
    resources: tuple[Resource, ...] = ()
    register_holds: dict[str, dict[str, int]] = field(default_factory=dict)

    @classmethod
    def packet_queues(cls, pipeline: Pipeline) -> Execution:
        return cls({"packet_pipeline": pipeline.record()})

    @classmethod
    def fenced(
        cls, isa: rocc.InstructionCatalog, *, ingress: str, visibility: str, source: str,
        ordered: StoreUpdates, dispatched: StoreUpdates | None = None, selectors: IssueSelectors | None = None,
    ) -> Execution:
        """Order state with the stores that read it. Dispatch-time changes bypass that ordering."""
        if not source.strip():
            raise ValueError("expected a source for store ordering")
        updates = ordered.bind(isa)
        immediate = dispatched.bind(isa) if dispatched is not None else {}
        if updates.keys() & immediate.keys():
            raise ValueError("store state cannot be both ordered and dispatch-time")
        description = f"Stores observe updates to {', '.join(updates)} in program order."
        if immediate:
            description += f" Host updates to {', '.join(immediate)} take effect at dispatch, outside that order."
        protocol = fenced_queues(ingress=ingress, store_state=description, host_visibility=visibility)
        protocol["store_updates"] = {"source": source, "ordered": updates, "dispatched": immediate}
        if selectors is None:
            return cls(protocol)
        resources = selectors.resources
        protocol["issue_selectors"] = {"source": selectors.source, "resources": [r.name for r in resources]}
        return cls(protocol, resources=resources)

    @classmethod
    def reserved(
        cls, *, rows: RowTransfer, ingress: str, load: RowEvent, store: RowEvent,
        visibility: str, extensions: tuple[str, ...] = (),
    ) -> Execution:
        if not isinstance(load, RowEvent) or not isinstance(store, RowEvent):
            raise TypeError("expected local row completion events")
        protocol = reservation_station(
            rows=rows, ingress=ingress, load_ready=load.value, store_ready=store.value, host_visibility=visibility,
        )
        return cls(protocol, extensions=extensions)

    @classmethod
    def tagged(
        cls, isa: rv32.InstructionCatalog,
        *,
        ingress: str,
        wait: rv32.Instruction,
        ready: str,
        halt: Halt,
        visibility: str,
        period: int,
        slot_bytes: int,
        imem_bytes: int,
        frame_bytes: int,
        frame_guard_bytes: int,
        separate_ports: tuple[str, ...] = (),
        headroom: int = 0,
        writeback: tuple[WritebackPool, ...] = (),
        row_ports: RowPorts | None = None,
        bank_port: BankPort | None = None,
        register_holds: dict[str, dict[str, int]] | None = None,
    ) -> Execution:
        if (
            min(period, slot_bytes, imem_bytes, frame_bytes) < 1
            or not 0 <= frame_guard_bytes < frame_bytes
        ):
            raise ValueError("invalid issue period or image capacity")
        if isa[wait.name] is not wait or isa.controllers.get(wait.name, {}).get("kind") != "wait":
            raise ValueError("expected a channel wait from the selected catalog")
        protocol = tagged_dma(
            ingress=ingress,
            wait=(wait,),
            ready_region=ready,
            scalar_halt={
                "byte_offset": halt.byte_offset,
                "mask": halt.mask,
                "read": halt.read,
            },
            host_visibility=visibility,
        )
        protocol.update(
            image_capacity={
                "slot_bytes": slot_bytes,
                "imem_bytes": imem_bytes,
                "frame_bytes": frame_bytes,
                "frame_guard_bytes": frame_guard_bytes,
            },
            separate_port_types=list(separate_ports),
            scaled_pack_headroom=headroom,
        )
        if bank_port is not None:
            protocol["bank_port"] = asdict(bank_port)
        if row_ports is not None:
            protocol["row_ports"] = asdict(row_ports)
        if writeback:
            pools = {pool.name: pool.record() for pool in writeback}
            if len(pools) != len(writeback):
                raise ValueError("duplicate writeback pool")
            protocol["writeback"] = pools
        return cls(protocol, period, register_holds=register_holds or {})


class Interface(Protocol):
    """An instruction transport supplies projections for the existing artifact readers."""

    def project(self, target: SoftwareTarget) -> Record: ...


@dataclass(frozen=True)
class PacketStream:
    """Packets are supplied by an instruction stream with no implicit host registers."""

    def project(self, target: SoftwareTarget) -> Record:
        from .isa.packets import InstructionCatalog

        if not isinstance(target.isa, InstructionCatalog):
            raise TypeError("expected a packet catalog")
        return binding(host_registers="none", roles={}, command_effects={}, memory_reads={}, memory_writes={})


@dataclass(frozen=True, kw_only=True)
class DirectPort:
    """A port with direct host transfers and no implicit local storage claim."""

    registers: str
    loads: tuple[tuple[rv32.Instruction, Transfer], ...] = ()
    stores: tuple[tuple[rv32.Instruction, Transfer], ...] = ()

    def project(self, target: SoftwareTarget) -> Record:
        isa = target.isa
        if not isinstance(isa, rv32.InstructionCatalog):
            raise TypeError("expected a word catalog")
        seen: set[str] = set()
        roles: dict[str, list[str]] = {}
        reads: Record = {}
        writes: Record = {}
        for mode in isa.build():
            if "lane_transfer" not in mode:
                continue
            access = AccessBinding.read(mode)
            if access.bank != self.registers:
                raise ValueError(f"{mode['id']}: unexpected address register file")
            name, role = mode["id"], access.rule.direction
            seen.add(name)
            roles.setdefault(role, []).append(name)
            effects = reads if role == "load" else writes
            effects[name] = access.footprint()
        for role, ports, effects in (
            ("load", self.loads, reads),
            ("store", self.stores, writes),
        ):
            for op, transfer in ports:
                if isa[op.name] is not op or op.name in seen:
                    raise ValueError(f"unknown or repeated transfer {op.name}")
                seen.add(op.name)
                roles.setdefault(role, []).append(op.name)
                effects[op.name] = footprint(transfer.record())
        return binding(
            host_registers=self.registers,
            roles=roles,
            command_effects={},
            memory_reads=reads,
            memory_writes=writes,
        )


class Capability(Protocol):
    def bind(self, record: Record) -> None: ...


@dataclass(frozen=True)
class Option:
    """Extra capabilities available only under a validated hardware profile."""

    key: str
    selection: Selection
    capabilities: tuple[Capability, ...]


class Architecture(Software[ConfigT, CatalogT], Generic[ConfigT, CatalogT]):
    """Bind every section once, for the same configuration and catalog."""

    name: str
    unresolved: tuple[str, ...] = ()

    @abstractmethod
    def storage(self) -> Storage: ...

    @abstractmethod
    def compute(self) -> Compute: ...

    @abstractmethod
    def dataflow(self) -> Dataflow | None: ...

    @abstractmethod
    def transfers(self) -> Transfers: ...

    @abstractmethod
    def execution(self) -> Execution: ...

    @abstractmethod
    def interface(self) -> Interface: ...

    @cached_property
    def memory(self) -> Storage:
        return self.storage()

    @cached_property
    def engines(self) -> Compute:
        return self.compute()

    @cached_property
    def links(self) -> Transfers:
        return self.transfers()

    @cached_property
    def issue(self) -> Execution:
        return self.execution()

    @cached_property
    def device(self) -> SoftwareTarget:
        if not self.name:
            raise ValueError("expected an architecture name")
        flow = self.dataflow()
        if flow is None and (self.engines.matrix or self.engines.indexed or self.engines.vector.mappings):
            raise ValueError("compute mappings require explicit dataflow")
        return SoftwareTarget(
            self.name,
            self.isa,
            memories=self.memory.memories,
            storage=self.memory.managed,
            address_spaces=dict(self.memory.spaces),
            movers=self.links.movers,
            moves=self.links.moves,
            transfer_cycles=dict(self.links.cycles),
            dot=self.engines.matrix,
            indexed=self.engines.indexed,
            readouts=self.engines.readouts,
            lanes=self.engines.vector.mappings,
            references=self.engines.vector.references,
            programming=self.issue.protocol,
            issue_period=self.issue.issue_period,
            register_holds=self.issue.register_holds,
            extensions=self.issue.extensions,
            unresolved=self.unresolved,
            flow=flow,
            resources=self.issue.resources,
        )

    def profile(self, profile: Record) -> Option:
        raise ValueError("design declares no profile selection")

    def apply_profile(self, record: Record, profile: Record) -> None:
        option = self.profile(profile)
        if not option.key or option.key in record["config"]["parameters"]:
            raise ValueError("expected a new profile key")
        for capability in option.capabilities:
            capability.bind(record)
        option.selection.bind(record, option.key)

    def target(self) -> SoftwareTarget:
        return self.device

    def traffic(self) -> Record:
        return self.interface().project(self.device)
