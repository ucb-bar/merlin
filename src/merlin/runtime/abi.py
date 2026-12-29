"""Merlin's bare-pointer calling convention for compiled forward functions."""

import math
import struct
from dataclasses import dataclass

from merlin.compiler.frontend import ir

# ``i1`` is one byte per element holding 0 or 1: the storage LLVM gives ``memref<...xi1>`` (byte-addressed
# GEP, ``sb``/``lbu``) and numpy gives ``bool``.
CTYPES = {"i1": "uint8_t", "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t", "bf16": "uint16_t",
          "f8E4M3FN": "uint8_t", "f32": "float", "f64": "double"}

# ``merlin.c`` passes one pointer for each parameter. In the list form, a host region has the C signature
# ``void entry(void *base, void *const *list)``, with its temporary storage as a third pointer when it needs any.
# The list holds the same pointers in the same order. The driver passes a null base, and the region adds each pointer
# to it, because a memref can only be made as a view of another one.
POINTER_LIST_ABI = "merlin.c.list"


def canonical_element(token: str) -> str | None:
    """Map a declared scalar spelling to its supported MLIR element type."""
    if not isinstance(token, str):
        return None
    if token.startswith("int"):
        token = "i" + token.removeprefix("int")
    return token if token in CTYPES else None


@dataclass(frozen=True)
class Param:
    """One pointer parameter of ``forward``: an argument, or a result written through ``out``."""

    name: str
    element: str
    shape: tuple[int, ...]
    output: bool = False

    @property
    def ctype(self) -> str:
        element = canonical_element(self.element)
        if element is None:
            raise ValueError(f"{self.name}: element type {self.element} has no merlin.c mapping")
        return CTYPES[element]

    @property
    def sized_by_program(self) -> bool:
        """Whether only the running program knows this result's shape."""
        return any(extent < 0 for extent in self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.size * struct.calcsize({"uint8_t": "B", "int8_t": "b", "int16_t": "h", "int32_t": "i",
                                            "int64_t": "q", "uint16_t": "H", "float": "f", "double": "d"}[self.ctype])

    def declaration(self, *, named: bool = True) -> str:
        return f"{'' if self.output else 'const '}{self.ctype} *{self.name if named else ''}"


def signature(text: str, *, dialects=()) -> list[Param]:
    """The parameters of ``forward`` under ``merlin.c``: the function's arguments, then its results."""
    module = ir.parse(text, dialects=dialects)
    func = next(op for op in module.walk() if op.name == "func.func" and op.sym_name.data == "forward")
    kind = func.function_type
    params = [
        Param(arg.name_hint or f"arg{i}", str(t.element_type), tuple(int(d) for d in t.get_shape()))
        for i, (arg, t) in enumerate(zip(func.body.blocks[0].args, kind.inputs.data, strict=True))
    ]
    outputs = kind.outputs.data
    for i, t in enumerate(outputs):
        name = "out" if len(outputs) == 1 else f"out{i}"
        params.append(Param(name, str(t.element_type), tuple(int(d) for d in t.get_shape()), output=True))
    return params


def returns_descriptors(params: list[Param]) -> bool:
    """Whether the program returns memref descriptors through ``_mlir_ciface_forward`` instead of filling its outputs."""
    return any(p.output and p.sized_by_program for p in params)


def prototype(params: list[Param], *, named: bool = True) -> str:
    arguments = ", ".join(p.declaration(named=named) for p in params)
    return f"void forward({arguments or 'void'})"
