"""The objects a design's ``sw.py`` binds: storage, instruction steps, matrix units and their timing.

Every bundled design uses these names, so the same question has the same answer everywhere:
``unit.weight_slots``, ``unit.accumulators``, ``unit.first_product``, ``unit.tracker``. Steps hold the
ISA's own instruction objects. ``SoftwareTarget.software`` prints the record Merlin validates and exports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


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

    @classmethod
    def from_banks(cls, name, memory, *, lanes, format, **options):
        """Use the bank geometry from the hardware configuration."""
        if type(lanes) is not int or lanes <= 0:
            raise ValueError("expected a positive number of elements per row")
        return cls(name, memory.size, memory.row_bytes, lanes, format, memory.banks, **options)

    def tiles(self, rows, columns):
        """How many rows x columns tiles fit, each starting on its own row."""
        return self.bytes // self.row_bytes // (rows * -(-columns // self.row_elements))

    @property
    def address_unit(self):
        return self.unit_bytes or self.row_bytes

    def record(self):
        return {**({"bank_mapping": self.bank_mapping} if self.bank_mapping else {}),
                "bytes": self.bytes, "banks": self.banks, "row_elements": self.row_elements, "format": self.format,
                "address_unit": {"kind": self.unit, "bytes": self.address_unit}}


@dataclass(frozen=True)
class RegisterFile:
    """A file of matrix registers, declared in the ISA view's ``state``."""
    name: str
    holds: object                   # merlin.contracts.isa.operands.Registers

    def tiles(self, rows, columns):
        return self.holds.count // (-(-rows // self.holds.rows) * -(-columns // self.holds.lanes))


@dataclass(frozen=True, init=False)
class Step:
    """An instruction with the fields a mapping fixes.

    An integer control is a constant. A string names a value the compiler selects.
    """
    instruction: object
    form: str | None
    controls: dict

    def __init__(self, instruction, form=None, /, **controls):
        for name, value in (("instruction", instruction), ("form", form), ("controls", controls)):
            object.__setattr__(self, name, value)
        for name in controls:
            self._register(name)

    @classmethod
    def selecting(cls, instruction, *files):
        """The compiler selects the registers this instruction names in ``files``."""
        return cls(instruction, **{operand.name: operand.name for file in files for operand in instruction.operands
                                   if getattr(operand, "register_file", None) == file.name})

    def _register(self, name):
        """The source register holding a field, or None for a field of the instruction word."""
        if self.form is None:
            if name in {row["name"] for operand in getattr(self.instruction, "operands", ()) for row in operand.fields()}:
                return None
        else:
            payload = next((p for p in self.instruction.payloads if p.name == self.form), None)
            for register in payload.registers.records() if payload else ():
                if name in {row["name"] for row in register["fields"]}:
                    return register["register"]
        raise ValueError(f"{' '.join(filter(None, (self.instruction.name, self.form)))} has no field {name}")

    def field(self, name, *also_in):
        """Require this field on every form that shares the binding."""
        for step in (self, *also_in):
            step._register(name)
        return name

    def binding(self, name):
        """``[instruction, form, register, field]`` and the constant, when the step fixes one."""
        value = self.controls[name]
        return [self.instruction.name, self.form, self._register(name), name, *([value] if type(value) is int else [])]

    def record(self, role):
        place = lambda name: {"payload": self.form, "register": self._register(name)} if self.form else {}  # noqa: E731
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

    @property
    def last_row_launch(self):
        return (self.rows - 1) * self.row_ii

    @property
    def last_result_cycles(self):
        return self.first_result_cycles + self.last_row_launch

    def record(self):
        return {**{name: getattr(self, name) for name in self.__dataclass_fields__},
                "last_row_launch": self.last_row_launch, "last_result_cycles": self.last_result_cycles}


@dataclass(frozen=True)
class MatrixCapability:
    """One way a design computes a tile of a matrix product."""
    name: str
    tile: tuple[int, int, int]      # logical M, N, K
    operands: MatrixOperands
    equation: str                   # the reduction in nums.py
    result: dict
    load_weights: Step | None = None
    load_seed: Step | None = None   # loads a saved partial sum before the first product
    first_product: Step | None = None
    next_product: Step | None = None
    readout: Step | None = None
    loop: tuple[tuple[str, Step], ...] = ()  # the commands of a unit whose hardware sequences the products
    tracker: IssueTiming | None = None       # None: the hardware orders dependent commands
    transpose_weights: bool = False
    retained: tuple[str, ...] | None = None  # operands that may stay loaded between tiles
    indexing: dict | None = None

    @property
    def weight_slots(self):
        """Weight tiles resident at once, or None when the hardware does not expose them."""
        _, n, k = self.tile
        return self.operands.W and self.operands.W.tiles(k, n)

    @property
    def accumulators(self):
        """Tiles of partial sums live at once, or None when a hardware loop places them."""
        return None if self.loop else self.operands.C.tiles(*self.tile[:2])

    @property
    def steps(self):
        roles = ("load_weights", "load_seed", "first_product", "next_product", "readout")
        return self.loop or tuple((role, step) for role in roles if (step := getattr(self, role)))

    def record(self):
        shared = {} if self.indexing is None else {"indexing": self.indexing, "retained_inputs": list(self.retained)}
        return {"operation": "matmul", "tile": list(self.tile), "reduction": self.equation, **shared,
                "operand_storage": self.operands.A.name, "result_storage": self.operands.C.name,
                "transpose_weights": self.transpose_weights, "weight_slots": self.weight_slots,
                "result": self.result, "stages": [step.record(role) for role, step in self.steps]}


# C[m, n] = sum over k of A[m, k] * B[k, n]
PRODUCT_INDEXING = {"loops": ["m", "n", "k"], "reduce": "k", "lhs": ["m", "k"], "rhs": ["k", "n"], "out": ["m", "n"]}


@dataclass(frozen=True)
class TransferLimit:
    """What one command of a data mover may move."""
    max_row_bytes: int
    size_multiple: int
    address_multiple: int

    def record(self):
        return dict(self.__dict__)


@dataclass(frozen=True)
class Mover:
    """A data mover between the host and local memory."""
    name: str
    load: TransferLimit
    store: TransferLimit
    channels: int | None = None         # set when software selects one
    unordered: tuple[str, ...] = ()     # directions that later moves do not wait for in host memory

    @classmethod
    def symmetric(cls, name, dma, *, minimum_bytes=0, **options):
        """Same limits in both directions. Some movers always support at least one local row."""
        if type(minimum_bytes) is not int or minimum_bytes < 0:
            raise ValueError("minimum transfer capacity must be a nonnegative integer")
        limit = TransferLimit(max(dma.max_bytes, minimum_bytes), dma.aligned_to, dma.aligned_to)
        return cls(name, limit, limit, **options)

    def record(self):
        return {"load": self.load.record(), "store": self.store.record(),
                **({"channels": self.channels} if self.channels else {}),
                **({"unordered": list(self.unordered)} if self.unordered else {})}


@dataclass(frozen=True)
class SoftwareTarget:
    """What a compiler may use of one design. ``dot`` lists its matrix units."""
    name: str
    isa: object
    memories: tuple[Memory, ...]
    dot: tuple[MatrixCapability, ...]
    movers: tuple[Mover, ...]
    programming: dict
    unresolved: tuple[str, ...]
    address_spaces: dict = field(default_factory=dict)      # beyond the host and the memories
    issue_period: int | None = None                         # cycles between commands, when software places waits
    transfer_cycles: dict = field(default_factory=dict)     # cycles until the next move of this kind can start
    extra: dict = field(default_factory=dict)               # optional views, by record key

    def timing(self):
        units = {unit.name: unit.tracker.record() for unit in self.dot if unit.tracker}
        return {"timing": {"issue_period": self.issue_period, "transfers": self.transfer_cycles,
                           "mappings": units}} if units else {}

    def software(self, parameters):
        """The ``sw`` view of the design record."""
        spaces = self.address_spaces or {
            memory.name: {"unit": memory.unit, "bytes_per_unit": memory.address_unit} for memory in self.memories}
        return {
            "schema": "merlin.design.sw", "target": self.name, "configuration": parameters,
            "memories": {memory.name: memory.record() for memory in self.memories},
            "address_spaces": {"host": {"unit": "byte", "bytes_per_unit": 1}, **spaces},
            "transfers": {mover.name: mover.record() for mover in self.movers},
            "mappings": {unit.name: unit.record() for unit in self.dot},
            "programming": self.programming, "unresolved": list(self.unresolved),
            **self.timing(), **self.extra,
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
    operands: tuple


@dataclass(frozen=True)
class _RowValue:
    program: object
    name: str


class RowProgram:
    """Record dependencies as named stages. Only assigned values can be read."""

    def __init__(self, instructions, inputs):
        self._instructions = instructions
        self._values = {key: _RowValue(self, key) for key in inputs}
        self._stages = []

    def __getattr__(self, name):
        if name in self._values:
            return self._values[name]
        if name not in self._instructions:
            raise AttributeError(f"unknown row instruction or value {name}")

        def apply(*args):
            if len(args) not in (1, 2):
                raise ValueError("a row instruction requires one or two operands")
            operands = []
            for value in args:
                if isinstance(value, _RowValue) and value.program is self:
                    operands.append(value.name)
                elif type(value) is int and 0 <= value < 65536:
                    operands.append(value)
                else:
                    raise TypeError("expected a local row value or a 16-bit literal")
            return _RowOp(self._instructions[name], tuple(operands))
        return apply

    def __setattr__(self, name, value):
        if name.startswith("_"):
            return super().__setattr__(name, value)
        if name in self._values or name in self._instructions:
            raise ValueError(f"duplicate row name {name}")
        if not isinstance(value, _RowOp):
            raise TypeError("assign the result of an instruction")
        self._stages.append([name, value.instruction, *value.operands])
        self._values[name] = _RowValue(self, name)


class RowPrograms:
    """Bind operation names once and trace straight-line programs against the live catalog."""

    def __init__(self, isa, **instructions):
        self.instructions = {key: isa[name].name for key, name in instructions.items()}
        self.records = {}

    def __call__(self, function):
        from inspect import signature

        context, *inputs = signature(function).parameters
        if not inputs or function.__name__ in self.records or self.instructions.keys() & set(inputs):
            raise ValueError("expected a distinct row program with named inputs")
        row = RowProgram(self.instructions, inputs)
        if function(row, *row._values.values()) is not None or not row._stages:
            raise ValueError("assign at least one named row result")
        self.records[function.__name__] = dict(inputs=inputs, stages=row._stages)
        return function


def tagged_dma(*, ingress, wait, ready_region, scalar_halt, host_visibility):
    """Scalar issue is in order. A wait retires the selected DMA channel only."""
    if not wait or not all(isinstance(s, str) and s.strip() for s in (ingress, ready_region, host_visibility)):
        raise ValueError("tagged DMA requires ingress, a wait, a ready region and host visibility")
    return dict(
        ingress=ingress,
        issue_order="in_order",
        hazard_policy="software_scheduled",
        retirement="scalar_issue_with_asynchronous_engine_completion",
        wait_instructions=[instruction.name for instruction in wait],
        completion=dict(
            buffers="tagged_dma_retirement",
            result_ready=dict(region=ready_region),
            scalar_halt=scalar_halt,
            visibility=dict(unresolved=dict(subject="platform_memory_contract", reason=host_visibility)),
        ),
    )


def fenced_queues(*, ingress, store_state, host_visibility):
    """Hardware orders dependent commands. The host must fence before observing stores."""
    if any(not isinstance(text, str) or not text.strip() for text in (ingress, store_state, host_visibility)):
        raise ValueError("fenced queues require ingress, store ordering and host visibility")
    return dict(
        ingress=ingress,
        issue_order="dependency_ready_per_queue",
        hazard_policy="reservation_station",
        wait_instructions=[],
        store_state=store_state,
        retirement="fence_before_host_observation",
        completion=dict(unresolved=host_visibility),
    )


def reservation_station(*, rows: RowTransfer, ingress, load_ready, store_ready, host_visibility):
    """Dependency checks are per queue. Retirement alone does not imply host visibility."""
    return dict(
        row_transfer=asdict(rows),
        ingress=ingress,
        issue_order="dependency_ready_per_queue",
        hazard_policy="hardware_reservation_station",
        retirement="reservation_tag_completion",
        wait_instructions=[],
        completion=dict(
            buffers="platform_host_visibility",
            result_ready=dict(unresolved=dict(subject="machine_binding", reason=host_visibility)),
            engine=dict(region="issue.retire", load=load_ready, store=store_ready),
        ),
    )


def signed_result(bits):
    return {role: dict(dtype="sint", bits=bits) for role in ("readout", "application")}
