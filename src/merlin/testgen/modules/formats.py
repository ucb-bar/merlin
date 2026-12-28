"""PyTorch source probes use the product operand and vector storage formats.
The integer scales are fixture choices. FP8 casts do not simulate block scaling.
Placement and numerical agreement are measured separately by qualification.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from merlin.contracts.numerics.elementwise import MAX_POOL, SUM

STORED = {"i8": torch.int8, "i32": torch.int32, "f8E4M3FN": torch.float8_e4m3fn, "bf16": torch.bfloat16}
LARGEST_FP8 = 448
PER_ONE = 32            # the int8 number that stands for 1
AFTER_PRODUCT = 2.0**-7         # the scale of an int32 number, such as a sum of products, that is multiplied again
PRODUCTS = {"matmul", "__matmul__", "__rmatmul__", "linalg_matmul", "mm", "linear", "conv1d", "conv2d", "inner", "tensordot"}
POOLED = {"max_pool1d", "max_pool2d", "_max_pool1d", "_max_pool2d"}
TURNED = {"transpose", "t", "permute"}
CALLS = {               # the PyTorch calls that compute an operation of a design. Any other operation has the name of its call
    "matmul": PRODUCTS, MAX_POOL: POOLED, SUM: {"clamp"}, "transpose_e4m3": TURNED,
    "add": {"add", "radd", "iadd"}, "subtract": {"sub", "rsub"}, "multiply": {"mul", "rmul", "square"},
    "square": {"square", "pow"}, "cube": {"pow"}, "maximum": {"maximum", "relu", "clamp_min"},
    "row_max_total_broadcast": {"amax"}, "row_sum_f32_tree_broadcast": {"sum"},
}


@dataclass(frozen=True)
class Formats:
    """The formats of a product. ``admitted`` has the ranges of FP8 codes that it takes, if the design limits them."""

    operand: str        # MLIR types
    vector: str
    admitted: tuple = ()

    @property
    def integer(self):
        return self.operand == "i8"

    def start(self, value, kind):
        """A number that a program starts with, drawn as FP32, in the format ``kind``."""
        if not value.is_floating_point():
            return value
        if self.integer:
            narrow = torch.clamp(torch.round(value * PER_ONE), -128, 127)
            return (narrow if kind == self.operand else narrow / AFTER_PRODUCT).to(STORED[kind])
        if kind != self.operand:
            return value.to(STORED[kind])
        narrow = torch.clamp(value, -LARGEST_FP8, LARGEST_FP8).to(STORED[kind])
        if self.admitted:
            codes = narrow.view(torch.uint8)
            codes[~sum((codes >= low) & (codes <= high) for low, high in self.admitted).bool()] = 0
        return narrow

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


class _Products(TorchFunctionMode):
    """Converts the operands of every product, and widens a narrow number that anything else reads. ``others`` collects what
    is read by something else than a product, by the number that ``names`` has for it. ``calls`` collects the names of all calls."""

    def __init__(self, formats, names=None):
        super().__init__()
        self.formats, self.names, self.others, self.calls = formats, names or {}, set(), set()

    def _wide(self, value):
        self.others.add(self.names.get(id(value)))
        return value.to(STORED[self.formats.vector]) if value.dtype == STORED[self.formats.operand] else value

    def _all_wide(self, args):
        return [self._wide(one) if isinstance(one, torch.Tensor) else
                type(one)(self._all_wide(one)) if type(one) in (list, tuple) else one for one in args]

    def __torch_function__(self, call, types, args=(), kwargs=None):
        name, kwargs = getattr(call, "__name__", "").partition(".")[0], kwargs or {}       # matmul.default is a matmul
        self.calls.add(name.strip("_"))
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
    """A module that computes in the formats of a design. ``calls`` has the PyTorch functions that it calls."""

    def __init__(self, module, formats, calls):
        super().__init__()
        self.module, self.formats, self.calls = module, formats, calls

    def forward(self, *inputs):
        with _Products(self.formats):
            return self.module(*inputs)


def native(module, inputs, formats):
    """The module in the formats of a design, and its inputs. Both are drawn as FP32."""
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
    return Native(module, formats, watch.calls), tuple(
        narrow if ("input", i) in watch.others else formats.start(inputs[i], formats.operand) for i, narrow in enumerate(wide))


def _set(owner, name, value):
    if name in owner._parameters:
        owner._parameters[name] = nn.Parameter(value, requires_grad=False)
    else:
        owner._buffers[name] = value
