"""Lowering context shared by every operation family."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from .kir import Expr, Kernel
from .prims import Prims, View

BYTES = {"i1": 1, "i8": 1, "ui8": 1, "i16": 2, "i32": 4, "f32": 4, "f16": 2, "bf16": 2, "i64": 8, "f64": 8}


@dataclass(frozen=True)
class Tensor:
    """A dense row-major tensor in DRAM."""
    name: str
    shape: tuple
    dtype: str
    base: Expr

    @property
    def size(self):
        return prod(self.shape)

    @property
    def esize(self):
        return BYTES[self.dtype]

    @property
    def nbytes(self):
        return self.size * self.esize

    def view(self, cols=None):
        """2-D view with `cols` elements per row (default: the last extent). f32 storage is viewed as i32."""
        cols = cols or (self.shape[-1] if self.shape else 1)
        dt = {1: "i8", 4: "i32"}[self.esize]
        return View(self.base, self.size // cols, cols, cols * self.esize, dt)

    def raw(self, cols):
        """2-D view of the storage bytes with `cols` bytes per row."""
        return View(self.base, self.nbytes // cols, cols, cols, "i8")


class Ctx:
    def __init__(self, nargs):
        self.k = Kernel(nargs)
        self.p = Prims(self.k)
        self._n = 0

    def temp(self, shape, dtype, name=None):
        """Kernel-owned dense tensor (fresh storage; contents undefined until written)."""
        self._n += 1
        n = prod(shape) * BYTES[dtype]
        return Tensor(name or f"tmp{self._n}", tuple(shape), dtype, self.k.temp(n))

    def literal(self, array, dtype=None):
        """An immutable literal tensor from a numpy array."""
        import numpy as np
        a = np.ascontiguousarray(array)
        dt = dtype or {"int8": "i8", "int32": "i32", "float32": "f32"}[a.dtype.name]
        self._n += 1
        return Tensor(f"lit{self._n}", tuple(a.shape), dt, self.k.constant(a.tobytes()))
