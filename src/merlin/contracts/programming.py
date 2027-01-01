"""The objects a design's ``sw.py`` binds: storage, instruction steps, matrix units and their timing.

Every bundled design uses these names, so the same question has the same answer everywhere:
``unit.weight_slots``, ``unit.accumulators``, ``unit.first_product``, ``unit.tracker``. Steps hold the
ISA's own instruction objects. ``SoftwareTarget.software`` prints the record Merlin validates and exports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import (
    TYPE_CHECKING,
    Generic,
    ParamSpec,
    Protocol,
    TypedDict,
    TypeVar,
    Unpack,
)

from .dataflow import Dataflow, Engine
from .hardware.configuration import DMA, BankedMemory
from .hardware.placement import RowLayout
from .hardware.read_packets import GreedyReads
from .hardware.schedule import Buffer, Issue, Placement, Reservation, Resource, place
from .hardware.storage import SRAM
from .iteration import MATMUL, Contraction, Domain, Operand
from .numerics.declarations import ScalarArithmetic
from .numerics.regions import OPAQUE
from .views import Record, requirements

if TYPE_CHECKING:
    from .hardware.families import Matrix
    from .isa import rocc, rv32
    from .isa.operands import Registers
    from .kernels import Kernel

P = ParamSpec("P")


class ElementFormat(Protocol):
    @property
    def bits(self) -> int: ...


class MemoryOptions(TypedDict, total=False):
    bank_mapping: str
    unit: str
    unit_bytes: int


class MoverOptions(TypedDict, total=False):
    read_packets: GreedyReads
    channels: int
    unordered: tuple[str, ...]


@dataclass(frozen=True)
class Memory:
    """A local memory that commands address in ``unit``s."""
    name: str
    bytes: int
    row_bytes: int
    row_elements: int
    format: str
    banks: int | None = None        # None: the source does not state the partition
    unit: str = "local_row"
    unit_bytes: int | None = None   # None: one row
    bank_mapping: str | None = None
    rtl_fact: str | None = None

    @classmethod
    def view(cls, name: str, memory: SRAM, *, format: str, element: ElementFormat | None = None,
             bits: int | None = None, **options: Unpack[MemoryOptions]) -> Memory:
        """Use the arithmetic element width, or the raw container width for packed data."""
        if element is not None:
            if bits is not None:
                raise ValueError("specify the element or the container width once")
            bits = element.bits
        if bits is None:
            raise ValueError("a memory view requires an element or container width")
        if memory.banks is None and "bank_mapping" in options:
            raise ValueError("a bank mapping requires a known partition")
        if "unit_bytes" in options:
            unit = options["unit_bytes"]
            if type(unit) is not int or unit < 1 or memory.row_bytes % unit:
                raise ValueError("address units must divide a physical row")
        return cls(name, memory.size, memory.row_bytes, memory.lanes(bits), format, memory.banks,
                   rtl_fact=memory.rtl, **options)

    @classmethod
    def from_banks(cls, name: str, memory: BankedMemory, *, lanes: int, format: str,
                   **options: Unpack[MemoryOptions]) -> Memory:
        """Use the bank geometry from the hardware configuration."""
        if type(lanes) is not int or lanes <= 0:
            raise ValueError("expected a positive number of elements per row")
        return cls(name, memory.size, memory.row_bytes, lanes, format, memory.banks,
                   rtl_fact=memory.rtl, **options)

    def tiles(self, rows: int, columns: int) -> int:
        """How many rows x columns tiles fit, each starting on its own row."""
        return self.bytes // self.row_bytes // (rows * -(-columns // self.row_elements))

    def layout(self, *, single_bank: bool = False) -> RowLayout:
        """Use bank boundaries only when the declared row mapping establishes them."""
        if self.row_bytes <= 0 or self.bytes % self.row_bytes:
            raise ValueError(f"{self.name} needs whole rows")
        rows = self.bytes // self.row_bytes
        if not single_bank:
            return RowLayout(rows)
        if self.banks == 1:
            return RowLayout(rows, rows)
        if self.bank_mapping != "contiguous_rows" or not self.banks or rows % self.banks:
            raise ValueError(f"{self.name} has no known contiguous bank partition")
        return RowLayout(rows, rows // self.banks)

    @property
    def address_unit(self) -> int:
        return self.unit_bytes or self.row_bytes

    def record(self) -> Record:
        return {**({"bank_mapping": self.bank_mapping} if self.bank_mapping else {}),
                **({"rtl_fact": self.rtl_fact} if self.rtl_fact is not None else {}),
                "bytes": self.bytes, "banks": self.banks, "row_elements": self.row_elements, "format": self.format,
                "address_unit": {"kind": self.unit, "bytes": self.address_unit}}


@dataclass(frozen=True)
class RegisterFile:
    """A file of matrix registers, declared in the ISA view's ``state``."""
    name: str
    holds: Registers

    def tiles(self, rows: int, columns: int) -> int:
        return self.holds.count // (-(-rows // self.holds.rows) * -(-columns // self.holds.lanes))


@dataclass(frozen=True, init=False)
class Step:
    """An instruction with the fields a mapping fixes.

    An integer control is a constant. A string names a value the compiler selects.
    """
    instruction: rocc.Instruction | rv32.Instruction
    form: str | None
    controls: dict[str, int | str]

    def __init__(self, instruction: object, form: str | None = None, /, **controls: int | str) -> None:
        for name, value in (("instruction", instruction), ("form", form), ("controls", controls)):
            object.__setattr__(self, name, value)
        for name in controls:
            self._register(name)

    @classmethod
    def selecting(cls, instruction: rv32.Instruction, *files: RegisterFile) -> Step:
        """The compiler selects the registers this instruction names in ``files``."""
        return cls(instruction, **{operand.name: operand.name for file in files for operand in instruction.operands
                                   if getattr(operand, "register_file", None) == file.name})

    def _register(self, name: str) -> str | None:
        """The source register holding a field, or None for a field of the instruction word."""
        if self.form is None:
            if name in {row["name"] for operand in getattr(self.instruction, "operands", ()) for row in operand.fields()}:
                return None
        else:
            payload = next((p for p in getattr(self.instruction, "payloads", ()) if p.name == self.form), None)
            for register in payload.registers.records() if payload else ():
                if name in {row["name"] for row in register["fields"]}:
                    return str(register["register"])
        raise ValueError(f"{' '.join(filter(None, (self.instruction.name, self.form)))} has no field {name}")

    def field(self, name: str, *also_in: Step) -> str:
        """Require this field on every form that shares the binding."""
        for step in (self, *also_in):
            step._register(name)
        return name

    def binding(self, name: str) -> list[str | int | None]:
        """``[instruction, form, register, field]`` and the constant, when the step fixes one."""
        value = self.controls[name]
        return [self.instruction.name, self.form, self._register(name), name, *([value] if type(value) is int else [])]

    def record(self, role: str) -> Record:
        def place(name: str) -> Record:
            return {"payload": self.form, "register": self._register(name)} if self.form else {}

        return {"role": role, "instruction": self.instruction.name, "controls": [
            {"field": name, **place(name), "constant" if type(value) is int else "selector": value}
            for name, value in self.controls.items()]}


@dataclass(frozen=True)
class MatrixOperands:
    """Where a product finds its activations A and weights W, and keeps its partial sums C."""
    A: Memory | RegisterFile
    W: RegisterFile | None          # None: the hardware loop places the weights itself
    C: Memory | RegisterFile


@dataclass(frozen=True)
class IssueTiming:
    """When a unit's state is free again, in cycles after a product issues.

    Only a design whose software places the waits has one.
    """
    rows: int
    first_result_cycles: int        # the first row of sums can be read
    weight_read_cycles: int         # the weight slot can be refilled
    tracker_depth: int              # products in flight
    serialize_weight_fill: bool     # a product waits for a whole weight tile, not its first row
    serialize_accumulator_fill: bool
    read_ports: int                 # operand tiles it can read at once, one of them for a product
    row_ii: int = 1

    @classmethod
    def pipeline(
        cls, rows: int, *, startup: int, stages: int, skew: int = 0, trackers: int, read_ports: int, overlap_fills: bool,
    ) -> IssueTiming:
        """One row per cycle. Skew delays both the last weight read and the first result."""
        if any(type(x) is not int or x < 0 for x in (startup, stages, skew)) or type(overlap_fills) is not bool:
            raise ValueError("expected nonnegative pipeline delays and a fill policy")
        if any(type(x) is not int or x < 1 for x in (rows, trackers, read_ports)):
            raise ValueError("expected positive row, tracker and port counts")
        return cls(rows, startup + stages + skew, rows + skew, trackers, not overlap_fills, not overlap_fills, read_ports)

    @property
    def last_row_launch(self) -> int:
        return (self.rows - 1) * self.row_ii

    @property
    def last_result_cycles(self) -> int:
        return self.first_result_cycles + self.last_row_launch

    def record(self) -> Record:
        return {**{name: getattr(self, name) for name in self.__dataclass_fields__},
                "last_row_launch": self.last_row_launch, "last_result_cycles": self.last_result_cycles}


@dataclass(frozen=True)
class MatrixCapability:
    """One way a design computes a tile of a matrix product."""
    name: str
    tile: tuple[int, int, int]      # logical M, N, K
    operands: MatrixOperands
    equation: str                   # the reduction in nums.py
    result: Record
    load_weights: Step | None = None
    load_seed: Step | None = None   # loads a saved partial sum before the first product
    first_product: Step | None = None
    next_product: Step | None = None
    readout: Step | None = None
    loop: tuple[tuple[str, Step], ...] = ()  # the commands of a unit whose hardware sequences the products
    tracker: IssueTiming | None = None       # None: the hardware orders dependent commands
    transpose_weights: bool = False
    retained: tuple[str, ...] | None = None  # operands that may stay loaded between tiles
    indexing: Record | None = None
    family: Matrix | None = None

    def engine(self, name: str) -> Engine:
        return Engine(name, (self.name,), self.family)

    @property
    def domain(self) -> Domain[int]:
        projection = MATMUL if self.indexing is None else Contraction.read_matmul(self.indexing)
        return projection.bind(*self.tile)

    def scaled_readout(self, *, full: str, bias: Step, setting: Step, scale: str, relu: str, columns: int) -> Record:
        """A one-bit full/narrow selector and a separately programmed scale and activation."""
        raw = self.readout
        if raw is None or raw.controls.get(full) != 1:
            raise ValueError("expected an enabled full-width readout flag")
        if len(bias.controls) != 1 or type(columns) is not int or columns <= 0:
            raise ValueError("expected one bias control and positive scale width")
        if scale == relu or not {scale, relu} <= setting.controls.keys():
            raise ValueError("expected separate scale and activation controls")
        narrow = Step(raw.instruction, raw.form, **{full: 0})
        return {
            "raw": {"bias_preload": bias.binding(next(iter(bias.controls))), "control": raw.binding(full)},
            "scaled": {"control": narrow.binding(full), "scale": setting.binding(scale),
                       "scale_columns": columns, "relu_after_narrow": setting.binding(relu)},
        }

    def tile_shape(self, operand: Operand) -> tuple[int, int]:
        rows, cols = self.domain.shape(operand)
        return rows, cols

    @property
    def product_resources(self) -> tuple[Resource, ...]:
        if self.tracker is None:
            return ()
        return Resource(f"{self.name}.rows"), Resource(f"{self.name}.tracker", self.tracker.tracker_depth)

    def product_issue(self, name: str, start: int, *, after: tuple[str, ...] = (),
                      uses: tuple[str, ...] = ()) -> Issue:
        """A whole-tile dependency. The tracker retires as the last row arrives."""
        timing = self.tracker
        if timing is None:
            raise ValueError(f"{self.name}: no declared product timing")
        rows, tracker = self.product_resources
        return Issue(name, rows.name, start, timing.last_row_launch + 1, start + timing.last_result_cycles + 1,
                     after, uses, also=(Reservation(tracker.name, timing.last_result_cycles),))

    @property
    def weight_slots(self) -> int | None:
        """Weight tiles resident at once, or None when the hardware does not expose them."""
        return None if self.operands.W is None else self.operands.W.tiles(*self.tile_shape("rhs"))

    @property
    def accumulators(self) -> int | None:
        """Tiles of partial sums live at once, or None when a hardware loop places them."""
        return None if self.loop else self.operands.C.tiles(*self.tile_shape("out"))

    @property
    def steps(self) -> tuple[tuple[str, Step], ...]:
        roles = ("load_weights", "load_seed", "first_product", "next_product", "readout")
        return self.loop or tuple((role, step) for role in roles if (step := getattr(self, role)))

    def record(self) -> Record:
        if self.indexing is not None and self.retained is None:
            raise ValueError("indexed mappings must declare retained inputs")
        shared = {} if self.indexing is None else {"indexing": self.indexing, "retained_inputs": list(self.retained or ())}
        return {"operation": "matmul", "tile": list(self.tile), "reduction": self.equation, **shared,
                "operand_storage": self.operands.A.name, "result_storage": self.operands.C.name,
                "transpose_weights": self.transpose_weights, "weight_slots": self.weight_slots,
                "result": self.result, "stages": [step.record(role) for role, step in self.steps]}


# C[m, n] = sum over k of A[m, k] * B[k, n]
PRODUCT_INDEXING = MATMUL.record()


@dataclass(frozen=True)
class TransferLimit:
    """What one command of a data mover may move."""
    max_row_bytes: int
    size_multiple: int
    address_multiple: int

    def record(self) -> Record:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Mover:
    """A data mover between the host and local memory."""
    name: str
    load: TransferLimit
    store: TransferLimit
    channels: int | None = None         # set when software selects one
    unordered: tuple[str, ...] = ()     # directions that later moves do not wait for in host memory
    read_packets: GreedyReads | None = None

    @classmethod
    def symmetric(cls, name: str, dma: DMA, *, minimum_bytes: int = 0, **options: Unpack[MoverOptions]) -> Mover:
        """Same limits in both directions. Some movers always support at least one local row."""
        if type(minimum_bytes) is not int or minimum_bytes < 0:
            raise ValueError("minimum transfer capacity must be a nonnegative integer")
        limit = TransferLimit(max(dma.max_bytes, minimum_bytes), dma.aligned_to, dma.aligned_to)
        return cls(name, limit, limit, **options)

    def record(self) -> Record:
        return {"load": self.load.record(), "store": self.store.record(),
                **({"channels": self.channels} if self.channels else {}),
                **({"read_packets": self.read_packets.record()} if self.read_packets else {}),
                **({"unordered": list(self.unordered)} if self.unordered else {})}


@dataclass(frozen=True)
class AddressSpace:
    unit: str
    bytes_per_unit: int

    def __post_init__(self) -> None:
        if not self.unit or type(self.bytes_per_unit) is not int or self.bytes_per_unit <= 0:
            raise ValueError("an address space needs a unit and a positive byte width")


@dataclass(frozen=True)
class Move:
    format: str
    tile: tuple[int, int]
    instructions: tuple[rv32.Instruction, ...]

    def record(self) -> Record:
        if not self.instructions or len(self.tile) != 2 or any(type(n) is not int or n < 1 for n in self.tile):
            raise ValueError("expected a move with a positive tile and at least one instruction")
        return {"formats": [self.format], "tile": list(self.tile), "instructions": [i.name for i in self.instructions]}


@dataclass(frozen=True)
class LinearRegion:
    """Each output is a weighted sum of inputs plus a constant. Without ``inputs`` it is one unchanged element."""
    stages: tuple[tuple[str, Step], ...]
    inputs: tuple[str, ...] = ()
    result: str = OPAQUE
    weights: tuple[int, int] = (1, 1)
    terms: int | None = None        # None: only the result format bounds them
    products: str | None = None     # the matrix unit whose products of two inputs it can also sum

    def record(self) -> Record:
        return {"inputs": list(self.inputs) or OPAQUE, "terms": self.terms if self.inputs else 1,
                "weights": list(self.weights), "result": self.result,
                **({"products": self.products} if self.products else {}),
                "stages": [step.record(role) for role, step in self.stages]}


@dataclass(frozen=True)
class SoftwareTarget:
    """What a compiler may use of one design. ``dot`` lists its matrix units."""
    name: str
    isa: object
    memories: tuple[Memory, ...]
    dot: tuple[MatrixCapability, ...]
    movers: tuple[Mover, ...]
    programming: Record
    unresolved: tuple[str, ...]
    address_spaces: Record = field(default_factory=dict)      # beyond the host and the memories
    issue_period: int | None = None                         # cycles between commands, when software places waits
    transfer_cycles: Record = field(default_factory=dict)     # cycles until the next move of this kind can start
    extra: Record = field(default_factory=dict)               # optional views, by record key

    resources: tuple[Resource, ...] = ()
    flow: Dataflow | None = None
    storage: dict[str, BankedMemory] = field(default_factory=dict)
    readouts: dict[str, Record] = field(default_factory=dict)
    extensions: tuple[str, ...] = ()
    lanes: dict[str, Record] = field(default_factory=dict)
    references: dict[str, Record] = field(default_factory=dict)
    moves: dict[str, Move] = field(default_factory=dict)
    regions: dict[str, LinearRegion] = field(default_factory=dict)

    indexed: tuple[Kernel, ...] = ()

    def _capabilities(self) -> Record:
        result: Record = {}
        if self.indexed:
            result["indexed"] = {k.name: k.record() for k in self.indexed}
        if self.readouts:
            if self.readouts.keys() - {unit.name for unit in self.dot} - self.regions.keys():
                raise ValueError("readout names an unknown matrix unit or region")
            result["readout_bindings"] = self.readouts
        if self.regions:
            result["region_mappings"] = {name: region.record() for name, region in self.regions.items()}
        if self.storage:
            if self.storage.keys() & {m.name for m in self.memories}:
                raise ValueError("duplicate managed and directly addressed storage")
            result["storage_resources"] = {
                name: {"bytes": mem.size, "banks": mem.banks, "row_bytes": mem.row_bytes, "rtl_fact": mem.rtl}
                for name, mem in self.storage.items()
            }
        if self.extensions:
            result["host"] = {"extensions": list(self.extensions)}
        if self.lanes:
            result["elementwise_mappings"] = self.lanes
        if self.references:
            result["row_programs"] = self.references
        if self.moves:
            result["move_mappings"] = {k: move.record() for k, move in self.moves.items()}
        if shared := self.extra.keys() & result.keys():
            raise ValueError(f"duplicate software declarations: {sorted(shared)}")
        return result | self.extra

    @property
    def issue_resources(self) -> tuple[Resource, ...]:
        return self.resources + tuple(r for unit in self.dot for r in unit.product_resources)

    def place(self, issues: tuple[Issue, ...], buffers: tuple[Buffer, ...], *,
              single_bank: bool = False, budget: int = 100_000) -> Placement:
        requested = {b.memory for b in buffers}
        layouts = {m.name: m.layout(single_bank=single_bank) for m in self.memories if m.name in requested}
        return place(layouts, self.issue_resources, issues, buffers, budget=budget)

    def timing(self) -> Record:
        units = {unit.name: unit.tracker.record() for unit in self.dot if unit.tracker}
        return {"timing": {"issue_period": self.issue_period, "transfers": self.transfer_cycles,
                           "mappings": units}} if units else {}

    def software(self, parameters: Record) -> Record:
        """The ``sw`` view of the design record."""
        spaces = {k: asdict(v) if isinstance(v, AddressSpace) else v for k, v in self.address_spaces.items()} or {
            memory.name: {"unit": memory.unit, "bytes_per_unit": memory.address_unit} for memory in self.memories}
        return {
            "schema": "merlin.design.sw", "target": self.name, "configuration": parameters,
            "memories": {memory.name: memory.record() for memory in self.memories},
            "address_spaces": {"host": {"unit": "byte", "bytes_per_unit": 1}, **spaces},
            "transfers": {mover.name: mover.record() for mover in self.movers},
            "mappings": {unit.name: unit.record() for unit in self.dot},
            "programming": self.programming, "unresolved": requirements(self.unresolved),
            **({"resources": [asdict(r) for r in self.resources]} if self.resources else {}),
            **self.timing(), **self._capabilities(),
            **({"dataflow": self.flow.record()} if self.flow else {}),
        }


@dataclass(frozen=True)
class RowTransfer:
    """Operand roles in a row-transfer ABI. The layout comes from the selected ISA."""

    flush: str
    host_pitch: str
    input_pitch: str
    output_pitch: str
    gain: str
    repeat: str
    unused_operand: str


@dataclass(frozen=True)
class _RowOp:
    instruction: str
    operands: tuple[str | int, ...]


@dataclass(frozen=True)
class RowValue:
    program: RowProgram
    name: str

    def __call__(self, *args: RowValue | int) -> _RowOp:
        if self.name not in self.program._instructions:
            raise TypeError(f"{self.name} is a value, not an instruction")
        if len(args) not in (1, 2):
            raise ValueError("a row instruction requires one or two operands")
        operands: list[str | int] = []
        for value in args:
            if isinstance(value, RowValue) and self.program._values.get(value.name) is value:
                operands.append(value.name)
            elif type(value) is int and 0 <= value < 65536:
                operands.append(value)
            else:
                raise TypeError("expected a local row value or a 16-bit literal")
        return _RowOp(self.program._instructions[self.name], tuple(operands))


class RowProgram:
    """Record dependencies as named stages. Only assigned values can be read."""

    def __init__(self, instructions: dict[str, str], inputs: Iterable[str]) -> None:
        self._instructions = instructions
        self._values = {key: RowValue(self, key) for key in inputs}
        self._stages: list[list[str | int]] = []

    def __getattr__(self, name: str) -> RowValue:
        if name in self._values:
            return self._values[name]
        if name not in self._instructions:
            raise AttributeError(f"unknown row instruction or value {name}")

        return RowValue(self, name)

    def __setattr__(self, name: str, value: object) -> None:
        if name.startswith("_"):
            return super().__setattr__(name, value)
        if name in self._values or name in self._instructions:
            raise ValueError(f"duplicate row name {name}")
        if not isinstance(value, _RowOp):
            raise TypeError("assign the result of an instruction")
        self._stages.append([name, value.instruction, *value.operands])
        self._values[name] = RowValue(self, name)


class RowPrograms:
    """Bind operation names once and trace straight-line programs against the live catalog."""

    def __init__(self, isa: rv32.InstructionCatalog, **instructions: str) -> None:
        self.instructions = {key: isa[name].name for key, name in instructions.items()}
        self.records: dict[str, Record] = {}

    def __call__(self, function: Callable[P, None]) -> Callable[P, None]:
        self.add_equation(function)
        return function

    def add_equation(self, function: Callable[..., None]) -> None:
        from inspect import signature

        _context, *inputs = signature(function).parameters
        if not inputs or function.__name__ in self.records or self.instructions.keys() & set(inputs):
            raise ValueError("expected a distinct row program with named inputs")
        row = RowProgram(self.instructions, inputs)
        trace: Callable[..., object] = function
        if trace(row, *row._values.values()) is not None or not row._stages:
            raise ValueError("assign at least one named row result")
        self.records[function.__name__] = {"inputs": inputs, "stages": row._stages}


def tagged_dma(*, ingress: str, wait: tuple[rv32.Instruction, ...], ready_region: str, scalar_halt: Record, host_visibility: str) -> Record:
    """Scalar issue is in order. A wait retires the selected DMA channel only."""
    if not wait or not all(isinstance(s, str) and s.strip() for s in (ingress, ready_region, host_visibility)):
        raise ValueError("tagged DMA requires ingress, a wait, a ready region and host visibility")
    return {
        "ingress": ingress,
        "issue_order": "in_order",
        "hazard_policy": "software_scheduled",
        "retirement": "scalar_issue_with_asynchronous_engine_completion",
        "wait_instructions": [instruction.name for instruction in wait],
        "completion": {
            "buffers": "tagged_dma_retirement",
            "result_ready": {"region": ready_region},
            "scalar_halt": scalar_halt,
            "visibility": {"unresolved": {"subject": "platform_memory_contract", "reason": host_visibility}},
        },
    }


def fenced_queues(*, ingress: str, store_state: str, host_visibility: str) -> Record:
    """Hardware orders dependent commands. The host must fence before observing stores."""
    if any(not isinstance(text, str) or not text.strip() for text in (ingress, store_state, host_visibility)):
        raise ValueError("fenced queues require ingress, store ordering and host visibility")
    return {
        "ingress": ingress,
        "issue_order": "dependency_ready_per_queue",
        "hazard_policy": "reservation_station",
        "wait_instructions": [],
        "store_state": store_state,
        "retirement": "fence_before_host_observation",
        "completion": {"unresolved": host_visibility},
    }


def reservation_station(*, rows: RowTransfer, ingress: str, load_ready: str, store_ready: str,
                        host_visibility: str) -> Record:
    """Dependency checks are per queue. Retirement alone does not imply host visibility."""
    return {
        "row_transfer": asdict(rows),
        "ingress": ingress,
        "issue_order": "dependency_ready_per_queue",
        "hazard_policy": "hardware_reservation_station",
        "retirement": "reservation_tag_completion",
        "wait_instructions": [],
        "completion": {
            "buffers": "platform_host_visibility",
            "result_ready": {"unresolved": {"subject": "machine_binding", "reason": host_visibility}},
            "engine": {"region": "issue.retire", "load": load_ready, "store": store_ready},
        },
    }


def signed_result(bits: int) -> Record:
    return {role: {"dtype": "sint", "bits": bits} for role in ("readout", "application")}


@dataclass(frozen=True, kw_only=True)
class ImmediateRows:
    """One scalar immediate per command, applied to rows in a local memory."""

    command: str
    payload: str
    register: str
    selector: str
    immediate: str
    row_count: tuple[str, str]
    addresses: tuple[str, ...]
    opcodes: dict[str, int]
    live_buffers: int

    def __post_init__(self) -> None:
        if not self.addresses or type(self.live_buffers) is not int or self.live_buffers < 1:
            raise ValueError("a row mapping needs address fields and live storage")
        if not self.opcodes or len(set(self.opcodes.values())) != len(self.opcodes):
            raise ValueError("each scalar operation needs its own code")

    def bind(self, record: Record, *, mapping: str, semantics: str, arithmetic: ScalarArithmetic,
             format_name: str, memory: str, columns: int, tile_rows: int) -> None:
        """Check the selected payload and bound live tiles by both field widths and physical capacity."""
        forms = [form for row in record["isa"]["instructions"] if row["id"] == self.command
                 for form in row.get("payloads", ()) if form["name"] == self.payload]
        if len(forms) != 1:
            raise ValueError(f"expected one {self.command}.{self.payload} payload")
        fields: dict[tuple[str, str], Record] = {(reg["register"], field["name"]): field
                  for reg in forms[0]["registers"] for field in reg["fields"]}

        def field(register: str, name: str) -> Record:
            if (register, name) not in fields:
                raise ValueError(f"{self.command} has no {register}.{name}")
            return fields[register, name]

        def maximum(register: str, name: str) -> int:
            f = field(register, name)
            limit = f.get("maximum", (1 << f["width"]) - 1)
            if type(limit) is not int:
                raise ValueError(f"{register}.{name} needs an integer maximum")
            return limit

        selector = field(self.register, self.selector)
        if set(self.opcodes) != set(arithmetic.operations) or any(
            type(code) is not int or not selector.get("minimum", 0) <= code <= maximum(self.register, self.selector)
            or code % selector.get("step", 1) for code in self.opcodes.values()
        ):
            raise ValueError("operation codes disagree with the selected arithmetic or selector")
        if field(self.register, self.immediate)["width"] != arithmetic.format.bits:
            raise ValueError("immediate and element widths disagree")
        store = record["sw"]["memories"][memory]
        row_bytes = store["address_unit"]["bytes"]
        if (columns * arithmetic.format.bits != 8 * row_bytes or store["bytes"] % row_bytes
                or type(tile_rows) is not int or tile_rows <= 0):
            raise ValueError("vector lanes must occupy one addressable row")
        capacity = min(store["bytes"] // row_bytes, *(1 + maximum(self.row_count[0], name) for name in self.addresses))
        if not store["banks"] or capacity % (store["banks"] * tile_rows):
            raise ValueError("banks must contain whole addressable tiles")
        count = min(maximum(*self.row_count), capacity // (tile_rows * self.live_buffers) * tile_rows)
        if count < 1:
            raise ValueError("live buffers do not fit in local storage")
        ops = record["nums"].get("elementwise", {})
        mappings = record["sw"].get("elementwise_mappings", {})
        if mapping in mappings or semantics in ops:
            raise ValueError("duplicate elementwise binding")
        op = {"format": format_name, "rounding": arithmetic.rounding, "operations": list(arithmetic.operations)}
        instruction = {"id": self.command, "payload": self.payload, "register": self.register, "selector": self.selector,
                           "immediate": self.immediate, "rows": list(self.row_count), "opcodes": self.opcodes}
        bound = {"semantics": semantics, "columns": columns, "max_rows": count, "instruction": instruction}
        record["nums"]["elementwise"] = {**ops, semantics: op}
        record["sw"]["elementwise_mappings"] = {**mappings, mapping: bound}

ConfigT = TypeVar("ConfigT")
CatalogT = TypeVar("CatalogT")


@dataclass(frozen=True)
class Software(ABC, Generic[ConfigT, CatalogT]):
    """One selected hardware configuration and instruction catalog for both software views."""

    cfg: ConfigT
    isa: CatalogT

    def __post_init__(self) -> None:
        # Width-independent catalogs may be shared across several geometries.
        if getattr(self.isa, "configuration", self.cfg) != self.cfg:
            raise ValueError("instruction catalog and software select different hardware configurations")

    @abstractmethod
    def target(self) -> SoftwareTarget:
        """What can software issue and which resources can it use?"""

    @abstractmethod
    def traffic(self) -> Record:
        """What happens when those commands execute?"""

    def apply_profile(self, record: Record, profile: Record) -> None:
        raise ValueError("design declares no profile selection")
