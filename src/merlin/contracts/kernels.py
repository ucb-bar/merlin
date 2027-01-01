"""Static compute signatures shared by discovery and trace interpretation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import prod
from re import fullmatch
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256

from .dataflow import Engine
from .formulas import Symbols
from .indexed import Equation
from .isa.fields import OperandField
from .isa.lane_ops import LaneBinding, LaneEquation, RegisterPorts
from .isa.microcode import AddressProgram, AddressTable, MicrocodeWalk
from .isa.vector_ops import MapLanes, VectorBinding, vector_engine
from .numerics.words import WordOp
from .views import Record

if TYPE_CHECKING:
    from merlin.compiler.semantic.instruction import InstructionDescriptor

    from .isa.rv32 import Instruction, InstructionCatalog
    from .model import Design


def identity(equation: Equation) -> str:
    """Ignore axis and port names, preserving repeated operands and numerical policies."""
    row = equation.record()
    names: dict[str, int] = {}
    for port in row["ports"]:
        port["name"] = names.setdefault(port["name"], len(names))
    row["axes"] = [extent for _, extent in row["axes"]]
    return canonical_sha256(row)


@dataclass(frozen=True)
class Writeback:
    """Project low signed bits, with an independently clearable accumulator."""

    clear: str | None
    readout: str
    bits: int
    before_clear: bool

    def __post_init__(self) -> None:
        fields = (self.readout,) if self.clear is None else (self.clear, self.readout)
        if (not all(isinstance(x, str) and x.isidentifier() for x in fields)
                or type(self.before_clear) is not bool
                or type(self.bits) is not int or self.bits not in (8, 16, 32)):
            raise ValueError("invalid accumulator writeback")


@dataclass(frozen=True)
class Kernel:
    """One ISA form realizing a tensor equation on statically shaped ports."""

    name: str
    equation: Equation
    instruction: str
    inputs: tuple[str, ...]
    output: str
    writeback: Writeback | None = None
    program: AddressProgram | None = None
    registers: tuple[str, ...] = ()

    @classmethod
    def lanes(cls, name: str, equation: Equation, instruction: Instruction) -> Kernel:
        """Bind a pointwise equation to the read ports followed by the destination."""
        ports = instruction.lane_ports
        fields = (*ports.sources, ports.destination)
        tensors = (*equation.inputs, equation.output.tensor)
        views = tuple(f"{t.dtype}_{key}" for t, key in zip(tensors, fields, strict=True))
        return cls(name, equation, instruction.name, views[:-1], views[-1], registers=fields)

    @classmethod
    def microcoded(
        cls, name: str, instruction: str, table: AddressTable, body: Callable[[Symbols, MicrocodeWalk], None],
        writeback: Writeback, *, select: tuple[str, int] | None = None,
    ) -> Kernel:
        """Read the address program of one packet from its loops. `body` gets the packet fields and the walk."""
        walk = MicrocodeWalk(table, select)
        body(Symbols(), walk)
        if walk.update is None:
            raise ValueError(f"{name}: expected one tile update")
        equation, inputs, output, program = walk.update
        return cls(name, equation, instruction, inputs, output, writeback, program)

    @classmethod
    def pointwise(cls, catalog: InstructionCatalog, **names: str) -> tuple[Kernel, ...]:
        """Project named register equations in decode order, keeping the mnemonic by default."""
        result = []
        for op in catalog.instructions:
            if isinstance(op.parallel, Equation):
                result.append(cls.lanes(names.pop(op.name, op.name.lower()), op.parallel, op))
        if names:
            raise ValueError(f"no register equation for {sorted(names)}")
        return tuple(result)

    @classmethod
    def words(cls, catalog: InstructionCatalog, equations: tuple[Equation, ...], *,
              prefix: str = "", suffix: str = "") -> tuple[Kernel, ...]:
        """Bind active integer lanes by their operation, never by mnemonic spelling."""
        matches: dict[tuple[str, str | None], list[Instruction]] = {}
        for op in catalog.instructions:
            rule = op.parallel
            if not isinstance(rule, LaneEquation | MapLanes) or not isinstance(rule.operation, WordOp):
                continue
            dtype = None
            if isinstance(rule, LaneEquation):
                if rule.right not in {p.name for p in op.registers}:
                    continue
                dtype = f"int{rule.bits}"
            if kind := rule.operation.indexed:
                matches.setdefault((kind, dtype), []).append(op)
        result = []
        for eq in equations:
            if (eq.output.tensor.dtype not in ("int8", "int16", "int32", "int64")
                    or any(t.dtype != eq.output.tensor.dtype for t in eq.inputs)
                    or {eq.numerical_policy, *eq.input_policies} != {"wrap"}):
                raise ValueError("expected a same-width wrapping signed word equation")
            choices = matches.get((eq.op, eq.output.tensor.dtype), []) + matches.get((eq.op, None), [])
            if len(choices) != 1:
                names = [op.name for op in choices]
                raise ValueError(f"{eq.op}: expected one register equation, found {names}. Select with Kernel.lanes")
            result.append(cls.lanes(f"{prefix}{eq.op}{suffix}", eq, choices[0]))
        return tuple(result)

    def __post_init__(self) -> None:
        if (not isinstance(self.inputs, tuple) or not isinstance(self.instruction, str)
                or not all(isinstance(x, str) and x.isidentifier() for x in
                           (self.name, *self.instruction.split("."), *self.inputs, self.output))):
            raise ValueError("expected named kernel, instruction and storage ports")
        if len(self.inputs) != len(self.equation.inputs):
            raise ValueError("one storage required per input")
        if not isinstance(self.registers, tuple):
            raise TypeError("expected register field tuple")
        if self.registers and (
                self.writeback or self.program or len(self.registers) != len(self.inputs) + 1
                or not all(isinstance(key, str) and key.isidentifier() for key in self.registers)
                or len(set(self.registers)) != len(self.registers)
                or len({t.name for t in self.equation.inputs}) != len(self.inputs)
                or len(self.equation.output.tensor.shape) != 1
                or any(r.projection() != self.equation.output.projection() for r in self.equation.reads)):
            raise ValueError(f"{self.name}: expected one pointwise register equation")
        if self.program is not None and (not isinstance(self.program, AddressProgram) or self.writeback is None
                                         or len(self.program.table.columns) != len(self.inputs)):
            raise ValueError("expected one address column for the accumulator and each source")
        if self.writeback is not None:
            if not isinstance(self.writeback, Writeback):
                raise ValueError("expected a writeback rule")
            eq = self.equation
            seed = self.program.order.index(0) if self.program else len(self.inputs) - 1
            if (self.inputs[seed] != self.output or self.writeback.readout in self.inputs
                    or eq.output.tensor.dtype != "int32" or eq.reads[seed].projection() != eq.output.projection()
                    or eq.inputs[seed].dtype != eq.output.tensor.dtype
                    or (eq.op == "accumulate" and seed != len(self.inputs) - 1)):
                raise ValueError("writeback requires a matching accumulator and separate readout")
        if any(not port.shape for port in self.equation.inputs):
            raise ValueError("instruction descriptors require positive-rank inputs")

    def engine(self, name: str) -> Engine:
        return Engine(name, (self.name,))

    def descriptor(self) -> InstructionDescriptor:
        return self.equation.descriptor(self.name, input_storages=self.inputs, output_storage=self.output)

    def record(self) -> Record:
        row: Record = {"equation": self.equation.record(), "instruction": self.instruction,
                       "inputs": list(self.inputs), "output": self.output}
        if self.registers:
            row["registers"] = list(self.registers)
        if self.writeback:
            row["writeback"] = asdict(self.writeback)
        if self.program:
            row["program"] = self.program.record()
        return row

    @classmethod
    def read(cls, name: str, record: Record) -> Kernel:
        if (not isinstance(record, dict) or set(record) - {"writeback", "program", "registers"}
                != {"equation", "instruction", "inputs", "output"}
                or ("registers" in record and (not isinstance(record["registers"], list) or not record["registers"]))
                or not isinstance(record["inputs"], list)):
            raise ValueError("invalid kernel binding")
        writeback = None
        if "writeback" in record:
            item = record["writeback"]
            if not isinstance(item, dict) or set(item) != {"clear", "readout", "bits", "before_clear"}:
                raise ValueError("invalid writeback binding")
            writeback = Writeback(**item)
        return cls(name, Equation.from_record(record["equation"]), record["instruction"],
                   tuple(record["inputs"]), record["output"], writeback,
                   AddressProgram.read(record["program"]) if "program" in record else None,
                   tuple(record.get("registers", ())))


def kernels(design: Design) -> tuple[Kernel, ...]:
    table = design.software.get("indexed", {})
    if not isinstance(table, dict):
        raise TypeError("expected indexed compute bindings")
    return tuple(Kernel.read(name, row) for name, row in table.items())


def _matches_format(dtype: str, fmt: Record) -> bool:
    """Indexed ports carry numerical values. A bitcast needs its own equation."""
    bits = fmt["bits"]
    match fmt["kind"]:
        case "signed_integer":
            return dtype in (f"int{bits}", f"i{bits}")
        case "unsigned_integer":
            return dtype in (f"uint{bits}", f"u{bits}")
        case "floating":
            return dtype == fmt.get("name") and not fullmatch(r"u?int[0-9]+|[iu][0-9]+", dtype)
        case _:
            return False


def _check_lane_mapping(design: Design, kernel: Kernel, mode: Record) -> None:
    """A tensor view must apply the same register equation independently to each thread."""
    binding = LaneBinding.read(mode)
    op, eq = binding.rule, kernel.equation
    if (binding.immediate or eq.op != op.operation.indexed or len(eq.inputs) != 2
            or {eq.numerical_policy, *eq.input_policies} != {"wrap"}
            or any(port.dtype != f"int{op.bits}" for port in (*eq.inputs, eq.output.tensor))
            or any(read.projection() != eq.output.projection() for read in eq.reads)):
        raise ValueError(f"{kernel.name}: tensor mapping disagrees with the register equation")
    if kernel.registers and kernel.registers != (op.left, op.right, op.destination):
        raise ValueError(f"{kernel.name}: arithmetic source order differs from register equation")


def _check_registers(design: Design, kernel: Kernel, mode: Record) -> None:
    vector = VectorBinding.read(mode) if "vector_operation" in mode else None
    ports = vector.ports if vector else RegisterPorts.read(mode)
    eq = kernel.equation
    if kernel.registers != (*ports.sources, ports.destination):
        raise ValueError(f"{kernel.name}: register fields disagree with ISA operand order")
    views = (*kernel.inputs, kernel.output)
    tensors = (*eq.inputs, eq.output.tensor)
    for name, key, tensor in zip(views, kernel.registers, tensors, strict=True):
        memory = design.software["memories"].get(name)
        if name != f"{tensor.dtype}_{key}" or not memory:
            raise ValueError(f"{kernel.name}: invalid register view for {key}")
        bits = design.numerics["formats"][memory["format"]]["bits"]
        if memory["bytes"] * 8 != bits * prod(tensor.shape):
            raise ValueError(f"{kernel.name}: incompatible register width for {key}")
    flow = design.software.get("dataflow", {})
    engines = [name for name, bindings in flow.get("engines", {}).items() if kernel.name in bindings]
    if not engines:
        raise ValueError(f"{kernel.name}: register mapping needs a declared execution engine")
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    ports.allocate(fields, xlen=design.isa["xlen"])
    if vector:
        control = vector_engine(design.software).control
        assert control is not None
        if (not control.minimum_bits <= bits <= control.maximum_bits or bits & (bits - 1)
                or not isinstance(vector.rule, MapLanes) or not fields[vector.rule.bypass].accepts(1, xlen=1)):
            raise ValueError(f"{kernel.name}: no unmasked vector mapping for the selected element width")
    elif "register_equation" in mode:
        if eq != Equation.from_record(mode["register_equation"]):
            raise ValueError(f"{kernel.name}: tensor mapping disagrees with the register equation")
    elif "lane_operation" not in mode:
        raise ValueError(f"{kernel.name}: missing register equation")
    for engine in engines:
        family = flow.get("families", {}).get(engine, {})
        if vector:
            rule = vector.rule
            if (not isinstance(rule, MapLanes) or not isinstance(rule.operation, WordOp)
                    or family.get("family") != "vector" or not family.get("control")
                    or rule.operation.indexed != eq.op or {eq.numerical_policy, *eq.input_policies} != {"wrap"}
                    or any(t.dtype != f"int{bits}" for t in tensors)):
                raise ValueError(f"{kernel.name}: tensor mapping disagrees with the vector equation")
        elif family.get("family") != "simt" or eq.output.tensor.shape != (family["threads"],):
            raise ValueError(f"{kernel.name}: expected one register element per thread")


def validate_kernels(design: Design) -> None:
    from .isa.operands import commands

    forms = {key: mode for key, _, _, mode in commands(design.isa)}
    spaces = set(design.software["memories"]) | set(design.isa.get("state", {}))
    taken = {name for group in ("mappings", "elementwise_mappings", "move_mappings")
             for name in design.software.get(group, {})}
    selectors: dict[str, set[tuple[str, int] | None]] = {}
    register_forms: set[str] = set()
    for kernel in kernels(design):
        form = forms.get(kernel.instruction)
        if kernel.name in taken:
            raise ValueError(f"duplicate compute binding {kernel.name}")
        if form is None or form.get("availability", "available") != "available":
            raise ValueError(f"{kernel.name}: unavailable instruction form {kernel.instruction}")
        if not {*kernel.inputs, kernel.output} <= spaces:
            raise ValueError(f"{kernel.name}: unknown storage")
        if {"lane_operation", "vector_operation", "register_equation"}.intersection(form) and not kernel.registers:
            raise ValueError(f"{kernel.name}: use Kernel.lanes for a register equation")
        if "lane_operation" in form:
            _check_lane_mapping(design, kernel, form)
        if kernel.registers:
            if kernel.instruction in register_forms:
                raise ValueError(f"{kernel.name}: ambiguous register equation")
            register_forms.add(kernel.instruction)
            _check_registers(design, kernel, form)
        if program := kernel.program:
            fields = {field["name"]: OperandField(**field) for field in form["operands"]}
            cases = selectors.setdefault(kernel.instruction, set())
            if any(not program.select or not other or program.select[0] != other[0] or program.select == other
                   for other in cases):
                raise ValueError("overlapping packet selector conditions")
            cases.add(program.select)
            if program.select:
                field, code = program.select
                if field not in fields or not fields[field].accepts(code, xlen=form["width"]):
                    raise ValueError("packet selector exceeds its instruction field")
            if literal := program.broadcast:
                column = next(i for i, c in enumerate(program.table.columns) if c.name == literal.column)
                port = kernel.equation.inputs[program.order.index(column)]
                if (literal.enable not in fields or fields[literal.enable].width != 1
                        or literal.field not in fields or fields[literal.field].width != literal.bits
                        or port.dtype != "int32" or literal.bits > 31 + int(literal.signed)):
                    raise ValueError("incompatible broadcast fields or operand width")
            memories = design.software["memories"]
            memory = memories.get(program.memory)
            if (not memory or not set(kernel.inputs) <= memories.keys()
                    or 8 * memory["bytes"] % program.table.width
                    or not set(program.fields) <= {f["name"] for f in form["operands"]}
                    or form.get("byteorder") not in {"little", "big"}):
                raise ValueError("incompatible address table or packet fields")
        if update := kernel.writeback:
            memory = design.software["memories"].get(update.readout)
            if update.clear is not None and not any(
                f["name"] == update.clear and f["width"] == 1 for f in form["operands"]
            ):
                raise ValueError("writeback clear needs a one-bit instruction field")
            if (memory is None or not _matches_format(f"int{update.bits}", design.numerics["formats"][memory["format"]])
                    or prod(kernel.equation.output.tensor.shape) * update.bits > 8 * memory["bytes"]):
                raise ValueError("incompatible writeback storage")
        ports = (*kernel.equation.inputs, kernel.equation.output.tensor)
        for name, tensor in zip((*kernel.inputs, kernel.output), ports, strict=True):
            memory = design.memory(name)
            fmt = design.numerics["formats"][memory["format"]]
            if not _matches_format(tensor.dtype, fmt):
                kind = fmt["kind"].removesuffix("_integer")
                raise ValueError(f"{kernel.name}: incompatible {kind} format for {name}, "
                                 f"expected {tensor.dtype} on port {tensor.name}")
            if prod(tensor.shape) * fmt["bits"] > 8 * memory["bytes"]:
                raise ValueError(f"{kernel.name}: port exceeds {name} capacity")
