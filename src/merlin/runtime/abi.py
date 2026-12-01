"""Merlin's bare-pointer calling convention for compiled forward functions."""

import math
from dataclasses import dataclass

from merlin.compiler.frontend import ir

CTYPES = {"i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t", "f32": "float", "f64": "double"}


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

    def declaration(self) -> str:
        return f"{'' if self.output else 'const '}{self.ctype} *{self.name}"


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


def prototype(params: list[Param]) -> str:
    return f"void forward({', '.join(p.declaration() for p in params)})"
