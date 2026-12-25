"""Merlin's bare-pointer calling convention for compiled forward functions."""

import math
import struct
from dataclasses import dataclass

from merlin.compiler.frontend import ir

# ``i1`` is one byte per element holding 0 or 1: the storage LLVM gives ``memref<...xi1>`` (byte-addressed
# GEP, ``sb``/``lbu``) and numpy gives ``bool``. The FP6 and FP4 types also take one byte per element, with the code in the
# low bits. How a device packs them is part of its own operand layout.
CTYPES = {"i1": "uint8_t", "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t", "bf16": "uint16_t",
          **dict.fromkeys(("f8E4M3FN", "f8E5M2", "f8E8M0FNU", "f6E3M2FN", "f6E2M3FN", "f4E2M1FN"), "uint8_t"),
          "f32": "float", "f64": "double"}


@dataclass(frozen=True)
class Param:
    """One pointer parameter of ``forward``: an argument, or a result written through ``out``."""

    name: str
    element: str
    shape: tuple[int, ...]
    output: bool = False

    @property
    def ctype(self) -> str:
        if self.element not in CTYPES:
            raise ValueError(f"{self.name}: element type {self.element} has no merlin.c mapping")
        return CTYPES[self.element]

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


def prototype(params: list[Param], *, named: bool = True) -> str:
    arguments = ", ".join(p.declaration(named=named) for p in params)
    return f"void forward({arguments or 'void'})"
