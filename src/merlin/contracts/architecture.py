"""Hardware declarations and their projections into the public programming and command views."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import cached_property
from typing import Generic, Protocol, TypeVar, final

from .dataflow import Dataflow, Engine, dataflow
from .hardware.bank_ports import BankPort, RowWriters
from .hardware.completion import WritebackPool
from .hardware.configuration import DMA, BankedMemory
from .hardware.divergence import Warp
from .hardware.families import (
    BlockScaledArray,
    LaneFamily,
    MatrixProduct,
    SystolicArray,
)
from .hardware.lanes import SIMD, Vector
from .hardware.ports import RowPorts
from .hardware.profile import Selection
from .hardware.read_packets import GreedyReads
from .hardware.schedule import Resource
from .hardware.storage import SRAM
from .hardware.windows import ProductWindows
from .indexed import Equation
from .isa import packets, rocc, rv32
from .isa.contraction import ElementWidths
from .isa.effects import binding, footprint
from .isa.equations import Transfer
from .isa.lane_memory import AccessBinding
from .isa.operands import Registers
from .isa.pipeline import Pipeline
from .isa.row_products import ScaledRows
from .kernels import Kernel
from .numerics.blocks import PackedFormat
from .numerics.declarations import BinaryFloat
from .numerics.integer import Int, ThreadMath
from .numerics.lanes import LaneOps
from .numerics.scaled import BlockProduct
from .programming import (
    PRODUCT_INDEXING,
    AddressSpace,
    CatalogT,
    ConfigT,
    ElementFormat,
    LinearRegion,
    MatrixCapability,
    MatrixOperands,
    Memory,
    MemoryOptions,
    Move,
    Mover,
    RowTransfer,
    Software,
    SoftwareTarget,
    Step,
    fenced_queues,
    reservation_station,
    signed_result,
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

    @property
    def rtl(self) -> dict[str, str]:
        """Bind each software memory to its physical store in declaration order."""
        stores = {}
        for view in self.memories:
            if not view.rtl_fact:
                raise ValueError(f"{view.name}: missing physical store")
            stores[view.name] = view.rtl_fact
        return stores

    def __getitem__(self, name: str) -> Memory:
        for memory in self.memories:
            if memory.name == name:
                return memory
        raise KeyError(name)


@dataclass(frozen=True)
class Transfers:
    """An empty transfer section declares no separate data mover."""

    movers: tuple[Mover, ...] = ()
    moves: dict[str, Move] = field(default_factory=dict)
    cycles: dict[str, int] = field(default_factory=dict)

    @classmethod
    def greedy_dma(
        cls, name: str, bus: DMA, *, unordered: tuple[str, ...], minimum_bytes: int = 0,
    ) -> Transfers:
        """One symmetric mover. The bus limits read packets even when a row spans several."""
        return cls((Mover.symmetric(
            name, bus, unordered=unordered, minimum_bytes=minimum_bytes,
            read_packets=GreedyReads.from_dma(bus),
        ),))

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
        composites: tuple[str, ...] = (),
    ) -> VectorUnit:
        """Export all direct mathematical rules except explicitly internal operations."""
        if set(internal) - ops.rules.keys() or set(ops.rules) - math.keys():
            raise ValueError("unknown vector rule or missing arithmetic")
        if set(composites) - math.keys():
            raise ValueError("missing composite arithmetic")
        rules = [name for name in math if name in ops.rules and name not in internal]
        mappings = ops.mappings(*rules, width=width, rows=rows, composites=composites)
        if set(auxiliary) - mappings.keys():
            raise ValueError("unknown auxiliary mapping")
        return cls(mappings, ops.references(equations), (*auxiliary, *composites), Vector(width, simd))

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

    def scaled(
        self, modes: tuple[BlockProduct, ...], *, tile: int, windows: ProductWindows,
        names: dict[PackedFormat, str], direct_retains: tuple[str, ...] = (),
        table_state: dict[str, rocc.Instruction] | None = None, table_settings: dict[str, rocc.Instruction] | None = None,
    ) -> Compute:
        """Symmetric products. Only indexed modes sample the table configuration."""
        if not modes or len({mode.format for mode in modes}) != len(modes):
            raise ValueError("expected distinct enabled product formats")
        products = []
        for mode in modes:
            fmt = mode.format
            if fmt not in names:
                raise ValueError(f"no mapping for {fmt.name}")
            density = fmt.elements_per_byte
            array = BlockScaledArray(tile=tile, block=windows.group, packing=(density, density), panels=windows.panels)
            if fmt.native is not None:
                if not table_state and not table_settings:
                    raise ValueError("an indexed product needs its table source")
                product = array.packed(mode.name, group=fmt.native.group_size)
                mapping = self.bind(names[fmt], product, state=table_state, settings=table_settings)
            elif density == 1:
                mapping = self.bind(names[fmt], array.native(mode.name), retained=direct_retains)
            else:
                mapping = self.bind(names[fmt], array.packed(mode.name))
            products.append(mapping)
        return Compute(tuple(products))

    def bind(
        self,
        name: str,
        product: MatrixProduct,
        *,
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
            product.tile,
            self.operands,
            product.arithmetic,
            self.result,
            family=product.family,
            retained=retained,
            loop=inputs,
            indexing=PRODUCT_INDEXING,
        )


@dataclass(frozen=True)
class Compute:
    matrix: tuple[MatrixCapability, ...] = ()
    vector: VectorUnit = field(default_factory=lambda: VectorUnit({}))
    readouts: dict[str, Record] = field(default_factory=dict)
    regions: dict[str, LinearRegion] = field(default_factory=dict)

    indexed: tuple[Kernel, ...] = ()

    def __post_init__(self) -> None:
        if len({m.name for m in self.indexed}) != len(self.indexed):
            raise ValueError("duplicate indexed mapping")
        if len({m.name for m in self.matrix}) != len(self.matrix):
            raise ValueError("duplicate matrix mapping")

    def standalone(self, name: str) -> Dataflow:
        """One engine with no declared handoffs. Separate units need an explicit path."""
        if bool(self.matrix) == bool(self.indexed) or self.vector.execution is not None:
            raise ValueError("expected a single matrix or indexed engine")
        return dataflow(self.matrix_engine(name) if self.matrix else self.indexed_engine(name))

    def matrix_engine(self, name: str) -> Engine:
        """Several arithmetic modes share the same hardware."""
        families = {mode.family for mode in self.matrix}
        if len(families) != 1 or None in families:
            raise ValueError("expected one declared matrix family")
        return Engine(name, tuple(mode.name for mode in self.matrix), self.matrix[0].family)

    def register_loop(self, name: str, family: LaneFamily) -> Dataflow:
        """An active lane can read the registers written by a previous instruction."""
        unit = self.indexed_engine(name).on(family)
        return unit.feeds(unit)

    def indexed_engine(self, name: str) -> Engine:
        """Group all indexed kernels on one unit in declaration order."""
        return Engine(name, tuple(kernel.name for kernel in self.indexed))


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
    """An empty section gives no completion or timing guarantee."""

    protocol: Record = field(default_factory=dict)
    issue_period: int | None = None
    extensions: tuple[str, ...] = ()
    resources: tuple[Resource, ...] = ()

    @classmethod
    def packet_queues(cls, pipeline: Pipeline) -> Execution:
        return cls({"packet_pipeline": pipeline.record()})

    @classmethod
    def fenced(
        cls, isa: rocc.InstructionCatalog, *, ingress: str, visibility: str, source: str,
        ordered: StoreUpdates, dispatched: StoreUpdates | None = None, selectors: IssueSelectors | None = None,
        row_writers: RowWriters | None = None,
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
        if row_writers is not None:
            protocol["row_writers"] = asdict(row_writers)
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
        return cls(protocol, period)


class Interface(Protocol):
    """An instruction transport supplies projections for the existing artifact readers."""

    def project(self, target: SoftwareTarget) -> Record: ...


@dataclass(frozen=True)
class PacketStream:
    """Packets are supplied by an instruction stream with no implicit host registers."""

    def project(self, target: SoftwareTarget) -> Record:
        if not isinstance(target.isa, packets.InstructionCatalog):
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

    engine: str | None = None

    def dataflow(self) -> Dataflow | None:
        if self.engine is None:
            raise ValueError("declare an engine or supply dataflow()")
        return self.engines.standalone(self.engine)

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
            regions=self.engines.regions,
            lanes=self.engines.vector.mappings,
            references=self.engines.vector.references,
            programming=self.issue.protocol,
            issue_period=self.issue.issue_period,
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


class ArrayGeometry(Protocol):
    @property
    def scratchpad(self) -> SRAM: ...

    @property
    def accumulator(self) -> SRAM: ...

    @property
    def dma(self) -> DMA: ...


ArrayConfig = TypeVar("ArrayConfig", bound=ArrayGeometry)


class SystolicArchitecture(Architecture[ArrayConfig, CatalogT]):
    """One scratchpad, a separate accumulator and symmetric DMA with greedy reads."""

    scratchpad_format: tuple[str, ElementFormat | int]
    accumulator_format: tuple[str, ElementFormat | int]
    scratchpad_mapping: str | None = None
    dma_unordered: tuple[str, ...]
    whole_rows: bool = False
    auxiliary: tuple[str, ...] = ()

    @property
    def widths(self) -> ElementWidths:
        """Element sizes when loading an operand or reading a full accumulator."""
        def bits(fmt: ElementFormat | int) -> int:
            return fmt if isinstance(fmt, int) else fmt.bits

        return ElementWidths(bits(self.scratchpad_format[1]), bits(self.accumulator_format[1]))

    def sequenced(
        self, launch: str, *, result: Record, state: dict[str, rocc.Instruction], settings: dict[str, rocc.Instruction],
    ) -> MatrixEngine:
        """The controller stages both panels and names the destination in the accumulator."""
        if not isinstance(self.isa, rocc.InstructionCatalog) or launch not in self.isa.controllers:
            raise ValueError("expected a matrix launch in the selected catalog")
        operands = MatrixOperands(self.memory["scratchpad"], None, self.memory["accumulator"])
        return MatrixEngine(
            isa=self.isa, launch=self.isa[launch], operands=operands, result=result, state=state, settings=settings,
        )

    def preloaded(
        self, name: str, arithmetic: str, *, rows: ScaledRows, registers: Registers,
        accumulate: str, vector: Iterable[str] = (), result: Record | None = None,
    ) -> Compute:
        """A square, weight-stationary array with raw and scaled readout of the same accumulator."""
        if rows.isa is not self.isa or registers.rows != registers.lanes:
            raise ValueError("expected a square weight tile and row commands from this catalog")
        if result is None:
            fmt = self.accumulator_format[1]
            if not isinstance(fmt, Int):
                raise ValueError("declare the result format for a non-integer accumulator")
            result = signed_result(fmt.bits)
        sums = self.memory["accumulator"]
        array = SystolicArray(tile=registers.lanes, arithmetic=arithmetic, stationary="rhs")
        product = rows.mapping(
            name, product=array, registers=registers, operand=self.memory["scratchpad"], accumulator=sums,
            accumulate=accumulate, result=result, readout=rows.raw,
        )
        return Compute((product,), VectorUnit.local(sums, *vector), readouts={name: rows.scaled(product)})

    @property
    def managed(self) -> tuple[tuple[str, BankedMemory], ...]:
        """Controller-owned banks retain the names and geometry of the configuration."""
        memories = []
        for name in self.auxiliary:
            memory = getattr(self.cfg, name, None)
            if not isinstance(memory, BankedMemory):
                raise TypeError(f"expected a banked memory for {name}")
            memories.append((name, memory))
        return tuple(memories)

    @final
    def storage(self) -> Storage:
        def view(name: str, memory: SRAM, layout: tuple[str, ElementFormat | int], mapping: str | None = None) -> Memory:
            fmt, element = layout
            options: MemoryOptions = {}
            if mapping is not None:
                options["bank_mapping"] = mapping
            bits = element if isinstance(element, int) else element.bits
            return Memory.view(name, memory, format=fmt, bits=bits, **options)

        inputs = view("scratchpad", self.cfg.scratchpad, self.scratchpad_format, self.scratchpad_mapping)
        sums = view("accumulator", self.cfg.accumulator, self.accumulator_format)
        banks = self.managed
        managed = dict(banks)
        if len(managed) != len(banks):
            raise ValueError("duplicate managed memory")
        return Storage((inputs, sums), managed=managed)

    @final
    def transfers(self) -> Transfers:
        minimum = max(mem.row_bytes for mem in self.memory.memories) if self.whole_rows else 0
        return Transfers.greedy_dma("dma", self.cfg.dma, minimum_bytes=minimum, unordered=self.dma_unordered)


PacketCatalog = TypeVar("PacketCatalog", bound=packets.InstructionCatalog)


class PacketArchitecture(Architecture[ConfigT, PacketCatalog]):
    """The packet pipeline owns DMA routes, queue depths and dependencies."""

    @final
    def transfers(self) -> Transfers:
        return Transfers()

    @final
    def execution(self) -> Execution:
        return Execution.packet_queues(self.isa.pipeline)

    @final
    def interface(self) -> Interface:
        return PacketStream()


class RegisterArchitecture(Architecture[ConfigT, CatalogT]):
    """Instructions access registers and host memory directly, with no separate mover or issue protocol."""

    port: DirectPort

    @final
    def transfers(self) -> Transfers:
        return Transfers()

    @final
    def execution(self) -> Execution:
        return Execution()

    @final
    def interface(self) -> Interface:
        if not isinstance(self.port, DirectPort):
            raise TypeError("expected a direct port for register instructions")
        if not isinstance(self.port.registers, str) or not self.port.registers.isidentifier():
            raise ValueError("expected a direct port with a named address register file")
        return self.port


@dataclass(frozen=True)
class Lanes:
    """A single register engine. Feedback declares a result-to-input handoff."""

    name: str
    family: LaneFamily
    bits: int
    words: tuple[Equation, ...]
    feedback: bool
    prefix: str = ""
    suffix: str = ""
    extra: tuple[Kernel, ...] = ()

    @classmethod
    def threads(
        cls, warp: Warp, math: ThreadMath, *, feedback: bool, name: str = "threads",
        suffix: str = "", extra: tuple[Kernel, ...] = (),
    ) -> Lanes:
        """One word per logical thread, even when a warp spans several SIMD passes."""
        if not isinstance(warp, Warp) or not isinstance(math, ThreadMath):
            raise TypeError("expected a warp and its word arithmetic")
        return cls(name, warp, math.word.bits, math.threads(warp.width), feedback, suffix=suffix, extra=extra)

    def __post_init__(self) -> None:
        if not isinstance(self.family, LaneFamily) or type(self.feedback) is not bool:
            raise TypeError("expected a lane family and explicit register feedback")
        if not self.words and not self.extra:
            raise ValueError("expected lane operations")


WordCatalog = TypeVar("WordCatalog", bound=rv32.InstructionCatalog)


class LaneArchitecture(RegisterArchitecture[ConfigT, WordCatalog]):
    """Project the same lane equations onto register storage, instructions and dataflow."""

    @abstractmethod
    def lanes(self) -> Lanes: ...

    @cached_property
    def unit(self) -> Lanes:
        return self.lanes()

    @final
    def storage(self) -> Storage:
        return Storage.registers(self.engines.indexed, bits=self.unit.bits)

    @final
    def compute(self) -> Compute:
        unit = self.unit
        words = Kernel.words(self.isa, unit.words, prefix=unit.prefix, suffix=unit.suffix)
        return Compute(indexed=words + unit.extra)

    @final
    def dataflow(self) -> Dataflow:
        unit = self.unit
        if unit.feedback:
            return self.engines.register_loop(unit.name, unit.family)
        return dataflow(self.engines.indexed_engine(unit.name).on(unit.family))
