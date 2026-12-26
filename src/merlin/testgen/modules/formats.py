"""The formats that a program starts in and computes in, read from the design, so that the host has nothing to convert.

The modules are written for any number format. ``Native`` runs one in two formats of a design: ``operand``, which the array
multiplies, and ``vector``, in which it adds up products and in which everything between two products is computed:

==============  ============  ==========
design          ``operand``   ``vector``
==============  ============  ==========
Gemmini         int8          int32
MX-Gemmini      FP8           BF16
Atlas           FP8           BF16
==============  ============  ==========

An input or a weight that is only multiplied is stored in ``operand``, any other one in ``vector``. A computed value that is
multiplied next is converted. Integer networks also pool their images in ``operand``, since they round a sum of products first.
Whether the device can do that is measured like any other step (:mod:`.scope`).

A design can also round every result to int8 before it stores it. Then no program can keep an int32 number, and :mod:`.quantized`
writes the modules.

What is left for later:

- Block scales, and the formats FP4 and FP6. A block-scaled FP8 counts as FP8 whose scales are all 1. ``Formats`` is the place
  to add them: it needs the codes and the scales of an operand, and the rule that the device has for the scales.
- A product is one operation in the captured program, not one call for each tile of the design.
- An FP8 number has no scale of its own. A value above 448 becomes 448, and small ones lose accuracy.
- :mod:`.scope` finds what an operation does in several steps only within one loop of the lowered program. MX-Gemmini's
  largest magnitude (``abs`` and ``reduce_max``) are two loops, so they count as work for the host.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from merlin.contracts.isa.computations import CONTRACTIONS
from merlin.contracts.isa.operations import format_rows, steps
from merlin.contracts.numerics.data_format import DataFormat

from . import quantized
from .sizes import usable

STORED = {"i8": torch.int8, "i32": torch.int32, "f8E4M3FN": torch.float8_e4m3fn, "bf16": torch.bfloat16}
LARGEST_FP8 = 448
PER_ONE = 32            # the int8 number that stands for 1
AFTER_PRODUCT = 2.0**-7         # the scale of an int32 number, such as a sum of products, that is multiplied again
PRODUCTS = {"matmul", "__matmul__", "__rmatmul__", "linalg_matmul", "mm", "linear", "conv1d", "conv2d", "inner", "tensordot"}
POOLED = {"max_pool1d", "max_pool2d", "_max_pool1d", "_max_pool2d"}
TURNED = {"transpose", "t", "permute"}


@dataclass(frozen=True)
class Formats:
    operand: str        # MLIR types
    vector: str
    stored: str = ""    # the format of every result, if it is not ``vector``

    @property
    def integer(self):
        return self.operand == "i8"

    @property
    def result(self):
        return self.stored or self.vector

    def record(self):
        return {name: kind for name, kind in asdict(self).items() if kind}

    def start(self, value, kind):
        """A number that a program starts with, drawn as FP32, in the format ``kind``."""
        if not value.is_floating_point():
            return value
        if self.stored:
            return quantized.start(value)
        if self.integer:
            narrow = torch.clamp(torch.round(value * PER_ONE), -128, 127)
            return (narrow if kind == self.operand else narrow / AFTER_PRODUCT).to(STORED[kind])
        return torch.clamp(value, -LARGEST_FP8, LARGEST_FP8).to(STORED[kind]) if kind == self.operand else value.to(STORED[kind])

    def narrow(self, value):
        """The same number in the format ``operand``."""
        if value.dtype != STORED[self.operand]:
            if self.integer:
                value = torch.clamp(torch.round(value.float() * AFTER_PRODUCT), -128, 127)
            else:
                value = torch.clamp(value.float(), -LARGEST_FP8, LARGEST_FP8)
            value = value.to(STORED[self.operand])
        return value

    def factor(self, value):
        """An operand of a product: a number of ``operand``, made as wide as the sum of the products."""
        return self.narrow(value).to(STORED[self.vector])


def formats_of(design):
    """The formats of the matrix products of a design that PyTorch can store. The widest sum counts. If the result of an integer product
    is as narrow as its operands, the device has scaled it, and the sum before that is int32 in every program."""
    found = {}
    for record in usable(design).values():
        if not CONTRACTIONS.intersection(steps(record)):
            continue
        for row, _ in format_rows(record):
            a, b, c = (DataFormat.from_record(name, design.numerics["formats"][name])
                       for name in (*list(row.values())[:2], row[record["results"][0]]))
            if a.element.mlir == b.element.mlir and a.element.mlir in STORED and c.element.mlir in STORED:
                scaled = a.element.mlir == c.element.mlir == "i8"
                found[Formats("i8", "i32", "i8") if scaled else Formats(a.element.mlir, c.element.mlir)] = c.element.bits
    if not found:
        raise ValueError(f"{design.name} has no matrix product in formats that PyTorch can store")
    return max(found, key=found.get)


class _Products(TorchFunctionMode):
    """Converts the operands of every product, and widens a narrow number that anything else reads. ``others`` collects what
    is read by something else than a product, by the number that ``names`` has for it."""

    def __init__(self, formats, names=None):
        super().__init__()
        self.formats, self.names, self.others = formats, names or {}, set()

    def _wide(self, value):
        self.others.add(self.names.get(id(value)))
        return value.to(STORED[self.formats.vector]) if value.dtype == STORED[self.formats.operand] else value

    def _all_wide(self, args):
        return [self._wide(one) if isinstance(one, torch.Tensor) else
                type(one)(self._all_wide(one)) if type(one) in (list, tuple) else one for one in args]

    def __torch_function__(self, call, types, args=(), kwargs=None):
        name, kwargs = getattr(call, "__name__", "").partition(".")[0], kwargs or {}       # matmul.default is a matmul
        if name in PRODUCTS:
            first, second, *rest = args     # a bias is among the rest: it is added
            return call(self.formats.factor(first), self.formats.factor(second), *self._all_wide(rest), **kwargs)
        if name in POOLED and self.formats.integer:
            return call(self.formats.narrow(args[0]), *args[1:], **kwargs)
        if name in TURNED:
            result = call(*args, **kwargs)
            if id(args[0]) in self.names:
                self.names[id(result)] = self.names[id(args[0])]
                self.names.setdefault("alive", []).append(result)       # an id is only unique as long as its object lives
            return result
        if not name.startswith("__get") and name not in ("to", "size", "dim", "float", "is_floating_point"):
            args = self._all_wide(args)
        return call(*args, **kwargs)


class Native(nn.Module):
    """A module that computes in the formats of a design."""

    def __init__(self, module, formats):
        super().__init__()
        self.module, self.formats = module, formats

    def forward(self, *inputs):
        with _Products(self.formats):
            return self.module(*inputs)


def computing(function, formats):
    """A function or a module without weights that computes in the formats of a design."""
    return quantized.Quantized(function) if formats.stored else Native(function, formats)


def native(module, inputs, formats):
    """The module in the formats of a design, and its inputs. Both are drawn as FP32."""
    if formats.stored:
        return quantized.quantized(module, inputs)
    weights = [(owner, name, value) for owner in module.modules()
               for name, value in (*owner._parameters.items(), *owner._buffers.items()) if value is not None]
    wide = [formats.start(value, formats.vector) for value in inputs]
    for owner, name, value in weights:
        _set(owner, name, formats.start(value.detach(), formats.vector))
    names = {id(value): ("input", i) for i, value in enumerate(wide)}
    names |= {id(getattr(owner, name)): ("weight", i) for i, (owner, name, _) in enumerate(weights)}
    with torch.no_grad(), _Products(formats, names) as watch:
        module(*wide)
    for i, (owner, name, value) in enumerate(weights):
        if ("weight", i) not in watch.others:
            _set(owner, name, formats.start(value.detach(), formats.operand))
    return Native(module, formats), tuple(
        narrow if ("input", i) in watch.others else formats.start(inputs[i], formats.operand) for i, narrow in enumerate(wide))


def _set(owner, name, value):
    if name in owner._parameters:
        owner._parameters[name] = nn.Parameter(value, requires_grad=False)
    else:
        owner._buffers[name] = value
