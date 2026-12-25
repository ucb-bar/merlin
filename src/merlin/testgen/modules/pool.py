"""The operators that a mix can use (:mod:`.mixes`), by the name of the ATen operator that each of them calls.

PyTorch has several operators for one computation: ``mul.Tensor``, ``mul.Scalar`` and ``multiply.Tensor`` are all products. A
compiler sees them as they are written, so each has an entry. ``.default`` is left out of a name. What follows a colon tells
two calls of one operator apart, such as ``amax:rows`` and ``amax:columns``.

To add an operator, add it to a table below. model2MLIR has to be able to lower it. Whether the device or the host runs it is
measured, and the report of a design lists the operators in its scope that nothing calls.

Every result is an FP32 matrix of ``tokens`` x ``width``, or has one row or one column of it, so that any operator can read it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

aten = torch.ops.aten


@dataclass(frozen=True)
class Operator:
    run: object             # a function of the operands. For a layer, it makes that function for a width
    operands: int = 1
    shape: object = None    # what it reads: "whole" matrices, or None for any shape
    axis: int | None = None         # an axis that has to be longer than one
    layer: bool = False


def full_name(name):
    """The ATen operator of an entry."""
    function, _, overload = name.partition(":")[0].partition(".")
    return f"aten.{function}.{overload or 'default'}"


def _call(name):
    function, _, overload = name.partition(".")
    return getattr(getattr(aten, function), overload or "default")


def _calls(names, *rest):
    """These operators, called with the operands and then with ``rest``."""
    return {name: lambda *operands, run=_call(name): run(*operands, *rest) for name in names.split()}


# region Element by element

ELEMENTWISE = {     # {number of operands: {name: function}}
    1: {**_calls("abs absolute neg negative relu square sqrt rsqrt reciprocal exp exp2 special_exp2 log log2 sin cos tanh sigmoid "
                 "special_expit silu gelu deg2rad"), "rad2deg": lambda x: aten.rad2deg.default(x * 0.5),
        **_calls("add.Scalar sub.Scalar subtract.Scalar rsub.Scalar", 2), **_calls("mul.Scalar multiply.Scalar", 0.5),
        **_calls("clamp clip", -1, 1), "clip:min": lambda x: aten.clip.default(x, -0.5),
        **_calls("clamp_min", -0.5), **_calls("clamp_max", 0.5), **_calls("pow.Tensor_Scalar", 3.0),
        "pow.Scalar": lambda x: aten.pow.Scalar(2.0, x),
        "float_power.Tensor_Scalar": lambda x: aten.float_power.Tensor_Scalar(x, 2.0).float(),      # it computes in FP64
        "float_power.Scalar": lambda x: aten.float_power.Scalar(2.0, x).float()},
    2: {**_calls("add.Tensor sub.Tensor subtract.Tensor rsub.Tensor mul.Tensor multiply.Tensor div.Tensor maximum max.other "
                 "minimum min.other pow.Tensor_Tensor ldexp.Tensor"),
        "float_power.Tensor_Tensor": lambda a, b: aten.float_power.Tensor_Tensor(a, b).float()},
    3: {**_calls("addcmul lerp.Tensor"), **_calls("margin_ranking_loss", 0.5, 0),
        "where.self": lambda a, b, c: torch.where(a > b, b, c)},
}

# endregion


# region Along the rows or columns. The axis stays, with one element, so the result can still meet the others.

BOTH = {
    "sum.dim_IntList": lambda x, axis: aten.sum.dim_IntList(x, [axis], True),
    "mean.dim": lambda x, axis: aten.mean.dim(x, [axis], True),
    "amax": lambda x, axis: aten.amax.default(x, [axis], True),
    "amin": lambda x, axis: aten.amin.default(x, [axis], True),
    "logsumexp": lambda x, axis: aten.logsumexp.default(x, [axis], True),
}
ROWS = {
    "max.dim": lambda x: aten.max.dim(x, 1, True)[0],
    "min.dim": lambda x: aten.min.dim(x, 1, True)[0],
    "trapz.dx": lambda x: aten.trapz.dx(x, dx=0.5, dim=1)[:, None],
    "trapezoid.dx": lambda x: aten.trapezoid.dx(x, dx=0.5, dim=1)[:, None],
}
COLUMNS = {
    "aminmax": lambda x: torch.add(*aten.aminmax.default(x, dim=0, keepdim=True)),
    "sum_to_size": lambda x: aten.sum_to_size.default(x, [1, x.shape[1]]),
}

# endregion


# region Whole matrices

def _image(x):
    """The rows as pixels of two lines, with a channel for each column."""
    return x.t().reshape(1, x.shape[1], 2, -1)


def _rows(image):
    return image.reshape(image.shape[1], -1).t()


def _halves(x):
    """Every second row and column, for an operator that makes a matrix twice as large."""
    return x[None, None, ::2, ::2]


def _one(x, column):
    """One element, without axes."""
    return x[0, column:column + 1].squeeze(0)


def _back(product):
    """a b^T is tokens x tokens. Times b it has the usual shape again."""
    return lambda a, b: product(a, b) @ b * (1 / b.shape[1])


def _real(spectrum):
    return torch.view_as_real(spectrum)[..., 0]


def _frequencies(x):
    """The size of the transform with as many frequencies as the matrix has columns."""
    return 2 * x.shape[1] - 2


WHOLE = {           # {number of operands: {name: function}}
    1: {**_calls("softmax.int", 1),
        "sum": lambda x: aten.sum.default(x)[None, None],
        "layer_norm": lambda x: aten.layer_norm.default(x, x.shape[1:]),
        "_native_batch_norm_legit_no_training": lambda x: aten._native_batch_norm_legit_no_training.default(
            x, None, None, torch.full(x.shape[1:], 0.5), torch.full(x.shape[1:], 2.0), 0.1, 1e-5)[0],
        "cat": lambda x: torch.cat(x.chunk(2, dim=1)[::-1], dim=1),
        "diff": lambda x: aten.diff.default(x, 1, 1, x[:, :1]),
        "pad": lambda x: aten.pad.default(x[1:], [0, 0, 0, 1]),
        "reflection_pad1d": lambda x: aten.reflection_pad1d.default(x[:, 1:-1], [1, 1]),
        "replication_pad1d": lambda x: aten.replication_pad1d.default(x[:, 1:-1], [1, 1]),
        "replication_pad2d": lambda x: aten.replication_pad2d.default(x[None, 1:-1, 1:-1], [1, 1, 1, 1])[0],
        "max_pool2d": lambda x: _rows(aten.max_pool2d.default(_image(x), 3, 1, 1)),
        "upsample_nearest2d.vec": lambda x: aten.upsample_nearest2d.vec(_halves(x), None, [2.0, 2.0])[0, 0],
        "upsample_bilinear2d.vec": lambda x: aten.upsample_bilinear2d.vec(_halves(x), None, False, [2.0, 2.0])[0, 0],
        "fft_rfft": lambda x: _real(aten.fft_rfft.default(x, _frequencies(x))),
        "fft_rfft2": lambda x: _real(aten.fft_rfft2.default(x, [x.shape[0], _frequencies(x)])),
        "fft_rfftn": lambda x: _real(aten.fft_rfftn.default(x, [x.shape[0], _frequencies(x)])),
        "logspace": lambda x: x * aten.logspace.default(-1, 1, x.shape[1], 2.0),
        "logspace.Tensor_Scalar": lambda x: aten.logspace.Tensor_Scalar(_one(x, 0), 1, x.shape[1], 2.0)[None],
        "logspace.Scalar_Tensor": lambda x: aten.logspace.Scalar_Tensor(-1, _one(x, 1), x.shape[1], 2.0)[None],
        "logspace.Tensor_Tensor": lambda x: aten.logspace.Tensor_Tensor(_one(x, 0), _one(x, 1), x.shape[1], 2.0)[None],
        "to.dtype:fp8": lambda x: torch.clamp(x * 16, -448, 448).to(torch.float8_e4m3fn).float() * (1 / 16)},
    2: {"matmul": _back(lambda a, b: aten.matmul.default(a, b.t())),
        "linalg_matmul": _back(lambda a, b: aten.linalg_matmul.default(a, b.t())),
        "inner": _back(aten.inner.default),
        "tensordot": _back(lambda a, b: aten.tensordot.default(a, b, [1], [1])),
        "chain_matmul": lambda a, b: aten.chain_matmul.default([a, b.t(), b]) * (1 / b.shape[1]),
        "linalg_multi_dot": lambda a, b: aten.linalg_multi_dot.default([a, b.t(), b]) * (1 / b.shape[1]),
        "outer": lambda a, b: aten.outer.default(a[:, 0], b[0]), "ger": lambda a, b: aten.ger.default(a[:, 0], b[0]),
        "kron": lambda a, b: aten.kron.default(a[:, :1], b[:1]),
        "glu": lambda a, b: aten.glu.default(torch.cat([a, b], 1), 1)},
    3: {"addr": lambda a, b, c: aten.addr.default(a, b[:, 0], c[0])},
}

# endregion


# region Layers, which have weights

class _Conv2d(nn.Conv2d):
    def forward(self, x):
        return _rows(super().forward(_image(x)))


class _Conv1d(nn.Conv1d):
    def forward(self, x):
        return super().forward(x.t()[None])[0].t()


class _BatchNorm(nn.BatchNorm1d):
    def __init__(self, width):
        super().__init__(width)
        self.running_mean, self.running_var = torch.randn(width), torch.rand(width) + 0.5


class _Integer(nn.Module):
    """An int8 matrix product with ReLU, scaled back to int8."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("weight", torch.randint(-128, 128, (width, width), dtype=torch.int8))

    def forward(self, x):
        x = torch.clamp(torch.round(x * 16), -128, 127).to(torch.int8)
        x = torch.relu(x.int() @ self.weight.int()).float() * (1 / 512)
        return torch.clamp(torch.round(x), -128, 127).to(torch.int8).float() * (1 / 16)


LAYERS = {
    "linear": lambda width: nn.Linear(width, width),
    "conv1d": lambda width: _Conv1d(width, width, 3, padding=1, bias=False),
    "conv1d.padding": lambda width: _Conv1d(width, width, 3, padding="same", bias=False),
    "conv2d": lambda width: _Conv2d(width, width, 3, padding=1, bias=False),
    "conv2d.padding": lambda width: _Conv2d(width, width, 3, padding="same", bias=False),
    "conv2d:depthwise": lambda width: _Conv2d(width, width, 3, padding=1, groups=width, bias=False),
    "batch_norm": _BatchNorm,
    "matmul:int8": _Integer,
}

# endregion


# Operators that a program for a device cannot have yet, so they have no entry above. A call that only fails for some operands
# is in known.py.
LEFT_OUT = {
    **dict.fromkeys(("_fft_r2c", "clamp.Tensor", "clamp_max.Tensor", "clamp_min.Tensor", "clip.Tensor", "index_add", "kthvalue",
                     "max", "max_pool1d", "min", "nansum", "trace"), "model2MLIR does not lower it"),
    **dict.fromkeys(("max_unpool2d", "max_unpool3d"), "PyTorch has no deterministic kernel for it"),
}

OPERATORS = {
    **{name: Operator(run, count) for count, table in ELEMENTWISE.items() for name, run in table.items()},
    **{f"{name}:{along}": Operator(lambda x, run=run, axis=axis: run(x, axis), axis=axis)
       for name, run in BOTH.items() for along, axis in (("rows", 1), ("columns", 0))},
    **{name: Operator(run, axis=1) for name, run in ROWS.items()},
    **{name: Operator(run, axis=0) for name, run in COLUMNS.items()},
    **{name: Operator(run, count, "whole") for count, table in WHOLE.items() for name, run in table.items()},
    **{name: Operator(run, 1, "whole", layer=True) for name, run in LAYERS.items()},
}
