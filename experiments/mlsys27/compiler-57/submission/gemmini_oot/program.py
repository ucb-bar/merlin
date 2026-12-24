"""Carrier-independent program: named tensors plus ordered semantic operations.

Both frontends (`merlin_iface` and linalg-on-tensors) produce this form; every lowering and the
command-buffer writer consume it.  Operations use the command-buffer ABI vocabulary in lower case
(see `command_buffer_abi.yaml`), so admission and arithmetic have one definition.
"""
from __future__ import annotations

from dataclasses import dataclass, field

DTYPE_BYTES = {"i1": 1, "i8": 1, "ui8": 1, "i16": 2, "f16": 2, "bf16": 2, "i32": 4, "f32": 4, "i64": 8, "f64": 8}
INPUT_ROLES = ("input", "weight", "bias", "scale")


class Decline(Exception):
    """The operation is well formed but not admitted. Becomes the explicit `declined` route."""

    def __init__(self, reason: str, op: str | None = None):
        super().__init__(reason)
        self.reason, self.op = reason, op


def prod(xs) -> int:
    r = 1
    for x in xs:
        r *= int(x)
    return r


def row_major(shape) -> list[int]:
    out, s = [], 1
    for d in reversed(shape):
        out.append(s)
        s *= d
    return out[::-1]


@dataclass
class Tensor:
    name: str
    shape: tuple
    dtype: str
    role: str
    data: bytes | None = None  # literal contents (little endian, row major) of a compiler constant

    @property
    def elem(self) -> int:
        return DTYPE_BYTES[self.dtype]

    @property
    def size(self) -> int:
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.size * self.elem


@dataclass
class Op:
    kind: str                      # ABI opcode in lower case, or a compiler-internal kind
    operands: dict                 # ABI operand key -> tensor name (dst included)
    attrs: dict = field(default_factory=dict)
    source: tuple = ()             # source op indices this op implements
    persist: list | None = None    # replacement command records when the kind has no 1:1 ABI spelling

    @property
    def dst(self) -> str:
        return self.operands["dst"]


@dataclass
class Task:
    """One contiguous step of an explicit whole-program kernel."""
    kind: str                      # e.g. "accel_mesh" or "host_scalar"
    source_ops: list               # direct source operation indices owned by this task
    ops: list                      # indices into Program.ops (device) or [] for host code
    reads: list = field(default_factory=list)   # declared tensors
    writes: list = field(default_factory=list)
    host: object = None            # callable(emitter) producing host LLVM operations


@dataclass
class Program:
    carrier: str                   # "iface" | "linalg"
    tensors: dict = field(default_factory=dict)
    ops: list = field(default_factory=list)
    outputs: list = field(default_factory=list)  # result order
    source_text: str = ""
    storage: dict = field(default_factory=dict)  # tensor -> tensor whose buffer already holds its exact bytes
    # Explicit whole-program boundary (see wholeprog.py); tasks is None for an ordinary command stream.
    tasks: list | None = None
    entry_bindings: list = field(default_factory=list)   # tensor names of the source arguments
    source_values: list = field(default_factory=list)    # (source op index, result index, tensor name)
    temporaries: list = field(default_factory=list)      # (tensor, source op index, result index, purpose)

    def add(self, name, shape, dtype, role, data=None) -> Tensor:
        if name in self.tensors:
            raise ValueError(f"tensor {name} declared twice")
        t = Tensor(name, tuple(int(d) for d in shape), dtype, role, data)
        self.tensors[name] = t
        return t

    def fresh(self, hint: str) -> str:
        i = 0
        while f"{hint}_{i}" in self.tensors:
            i += 1
        return f"{hint}_{i}"
