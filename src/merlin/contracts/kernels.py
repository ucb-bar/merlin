"""Static compute signatures shared by discovery and trace interpretation."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256

from .dataflow import Engine
from .indexed import Equation
from .views import Record

if TYPE_CHECKING:
    from merlin.compiler.semantic.instruction import InstructionDescriptor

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
class Kernel:
    """One ISA form realizing a tensor equation on statically shaped ports."""

    name: str
    equation: Equation
    instruction: str
    inputs: tuple[str, ...]
    output: str

    def __post_init__(self) -> None:
        if (not isinstance(self.inputs, tuple) or not isinstance(self.instruction, str)
                or not all(isinstance(x, str) and x.isidentifier() for x in
                           (self.name, *self.instruction.split("."), *self.inputs, self.output))):
            raise ValueError("expected named kernel, instruction and storage ports")
        if len(self.inputs) != len(self.equation.inputs):
            raise ValueError("one storage required per input")
        if any(not port.shape for port in (*self.equation.inputs, self.equation.output.tensor)):
            raise ValueError("instruction descriptors require positive-rank tensors")

    def engine(self, name: str) -> Engine:
        return Engine(name, (self.name,))

    def descriptor(self) -> InstructionDescriptor:
        return self.equation.descriptor(self.name, input_storages=self.inputs, output_storage=self.output)

    def record(self) -> Record:
        return {"equation": self.equation.record(), "instruction": self.instruction,
                "inputs": list(self.inputs), "output": self.output}

    @classmethod
    def read(cls, name: str, record: Record) -> Kernel:
        if (not isinstance(record, dict) or set(record) != {"equation", "instruction", "inputs", "output"}
                or not isinstance(record["inputs"], list)):
            raise ValueError("invalid kernel binding")
        return cls(name, Equation.from_record(record["equation"]), record["instruction"],
                   tuple(record["inputs"]), record["output"])


def kernels(design: Design) -> tuple[Kernel, ...]:
    table = design.software.get("indexed", {})
    if not isinstance(table, dict):
        raise TypeError("expected indexed compute bindings")
    return tuple(Kernel.read(name, row) for name, row in table.items())


def validate_kernels(design: Design) -> None:
    from .isa.operands import commands

    forms = {key: mode for key, _, _, mode in commands(design.isa)}
    spaces = set(design.software["memories"]) | set(design.isa.get("state", {}))
    taken = {name for group in ("mappings", "elementwise_mappings", "move_mappings")
             for name in design.software.get(group, {})}
    for kernel in kernels(design):
        form = forms.get(kernel.instruction)
        if kernel.name in taken:
            raise ValueError(f"duplicate compute binding {kernel.name}")
        if form is None or form.get("availability", "available") != "available":
            raise ValueError(f"{kernel.name}: unavailable instruction form {kernel.instruction}")
        if not {*kernel.inputs, kernel.output} <= spaces:
            raise ValueError(f"{kernel.name}: unknown storage")
        ports = (*kernel.equation.inputs, kernel.equation.output.tensor)
        for name, tensor in zip((*kernel.inputs, kernel.output), ports, strict=True):
            memory = design.software["memories"].get(name)
            if memory is None:
                continue  # State ports use ISA storage units.
            fmt = design.numerics["formats"][memory["format"]]
            if fmt.get("kind") == "signed_integer" and tensor.dtype not in (f"int{fmt['bits']}", f"i{fmt['bits']}"):
                raise ValueError(f"{kernel.name}: incompatible signed format for {name}")
            if "bits" in fmt and prod(tensor.shape) * fmt["bits"] > 8 * memory["bytes"]:
                raise ValueError(f"{kernel.name}: port exceeds {name} capacity")
