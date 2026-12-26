"""INT8 programs for a design that rounds every result to int8 before it stores it, written as PyTorch quantizes a network.

=======================================  ==============================================================================
part of a program                        how it is computed
=======================================  ==============================================================================
input, weight                            int8, and the largest weight of a layer is 127
bias                                     int32, often of more than 16 bits
matrix product, convolution, sum and     int8 numbers give an int32 result. A relu that follows still reads this result. Then one
product of two tensors                   scale brings the largest number to 127, and it is rounded to int8
relu, limits, maximum, pooling, moves    int8 numbers stay as they are
average                                  the mean, rounded to int8
everything else                          FP32, from the int8 number times 1/32
=======================================  ==============================================================================

A first run finds the scales. They are any FP32 numbers, as in a real network, so a device may only have a close one.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.overrides import TorchFunctionMode

PER_ONE = 32            # the int8 number that stands for 1
BIAS_PER_ONE = 2**17
PRODUCTS = {"matmul", "rmatmul", "linalg_matmul", "mm", "bmm", "linear", "conv1d", "conv2d", "inner", "tensordot"}
SUMS = {"add", "radd", "sub", "rsub", "subtract", "mul", "rmul", "multiply"}
LIMITS = {"clamp", "clip", "clamp_min", "clamp_max"}
KEPT = {"relu", "maximum", "minimum", "max", "min", "amax", "amin", "aminmax", "max_pool1d", "max_pool2d", "where", "gt", "lt", "ge", "le",
        "transpose", "t", "permute", "reshape", "view", "flatten", "squeeze", "unsqueeze", "expand", "repeat", "chunk", "split", "narrow",
        "getitem", "cat", "stack", "slice_scatter", "contiguous", "clone", "pad", "diagonal"}
AVERAGES = {"mean", "avg_pool1d", "avg_pool2d", "adaptive_avg_pool1d", "adaptive_avg_pool2d"}
PASSED = {"get", "to", "size", "dim", "float", "is_floating_point"}


def _int8(value):
    return torch.clamp(torch.round(value), -128, 127).to(torch.int8)


def _limit(number):
    """The int8 number for a limit. A small one that keeps a program away from 0, such as the one before a logarithm, still does so."""
    return number and (round(number * PER_ONE) or (1 if number > 0 else -1))


def _tensors(value):
    """The tensors among the arguments of a call."""
    if isinstance(value, torch.Tensor):
        return [value]
    return [one for part in value for one in _tensors(part)] if isinstance(value, (list, tuple)) else []


def _each(change, value):
    """The arguments of a call with every tensor changed."""
    if isinstance(value, torch.Tensor):
        return change(value)
    return type(value)(_each(change, part) for part in value) if type(value) in (list, tuple) else value


class _Int8(TorchFunctionMode):
    """Rounds the results of a program to int8. ``scales`` has the scale of each rounding in order, and new ones are added at its end."""

    def __init__(self, scales):
        super().__init__()
        self.scales, self.rounded, self.alive = scales, {}, []

    def narrow(self, value):
        """The int8 numbers for a result, which are computed once."""
        if value.dtype not in (torch.int32, torch.float32):
            return value
        if id(value) not in self.rounded:
            place = len(self.rounded)
            if place == len(self.scales):
                self.scales.append(127 / (float(value.abs().max()) or 127))
            self.rounded[id(value)] = _int8(value.float() * self.scales[place])
            self.alive.append(value)            # an id is only unique as long as its object lives
        return self.rounded[id(value)]

    def __torch_function__(self, call, types, args=(), kwargs=None):
        name, kwargs, tensors = getattr(call, "__name__", "").partition(".")[0].strip("_"), kwargs or {}, _tensors(args)
        real = any(value.dtype == torch.float32 for value in tensors)
        if name in PASSED or name == "relu" and len(tensors) == 1:
            return call(*args, **kwargs)
        if name in PRODUCTS:
            first, second, *rest = args
            return call(self.narrow(first).to(torch.int32), self.narrow(second).to(torch.int32), *rest, **kwargs)
        if name == "square" and not real:
            wide = self.narrow(args[0]).to(torch.int32)
            return wide * wide
        if name in SUMS and not real and len(tensors) == len(args):
            return call(*(self.narrow(value).to(torch.int32) for value in args), **kwargs)
        if name in AVERAGES and not real:
            return _int8(call(self.narrow(args[0]).float(), *args[1:], **kwargs))
        if name in LIMITS and not real and len(tensors) == 1:
            return call(self.narrow(args[0]), *map(_limit, args[1:]), **{key: _limit(one) for key, one in kwargs.items()})
        if name in KEPT and not real:
            return call(*_each(self.narrow, args), **kwargs)
        return call(*_each(self._real, args), **kwargs)

    def _real(self, value):
        value = self.narrow(value) if value.dtype == torch.int32 else value
        return value.float() * (1 / PER_ONE) if value.dtype == torch.int8 else value


class Quantized(nn.Module):
    """A module that computes in int8. Its first run decides on the scales."""

    def __init__(self, module):
        super().__init__()
        self.module, self.scales = module, []

    def forward(self, *inputs):
        with (mode := _Int8(self.scales)):
            results = self.module(*inputs)
        return _each(mode.narrow, results)


def start(value):
    """An input, drawn as FP32, in int8."""
    return _int8(value * PER_ONE) if value.is_floating_point() else value


def quantized(module, inputs):
    """The module with int8 weights and int32 biases, and its int8 inputs. Both are drawn as FP32."""
    for owner in module.modules():
        for table in (owner._parameters, owner._buffers):
            for name, value in table.items():
                if value is None or not value.is_floating_point():
                    continue
                bias = name == "bias" and isinstance(owner, (nn.Linear, _ConvNd))
                found = torch.round(value * BIAS_PER_ONE).to(torch.int32) if bias else _int8(value * (127 / (float(value.abs().max()) or 127)))
                table[name] = nn.Parameter(found.detach(), requires_grad=False) if table is owner._parameters else found
    module, inputs = Quantized(module), tuple(map(start, inputs))
    with torch.no_grad():
        module(*inputs)
    return module, inputs
