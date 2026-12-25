"""Small PyTorch modules from real networks. Together they emit the ATen operators that accelerators compute.

To add one, write the module and put ``@example`` with its inputs above it. Nothing else has to be declared: which
operators and computations it emits is measured (:mod:`merlin.testgen.modules.scope`). A module in a file of its own is
added with ``merlin design module-tests --modules FILE``.

A module is written for any number format. :mod:`.formats` makes it start in the formats of a design and compute in them, so it
holds no conversions itself.

A dimension of an input is a number or the name of a size: ``width`` is one tile of the design, ``hidden`` is two, and
``tokens`` is a few rows. The constructor gets the sizes that it has parameters for. With ``sweep``, a module is a matrix
product with the sizes ``m``, ``k`` and ``n``, and is tested with many shapes around a tile
(:mod:`merlin.testgen.modules.sizes`). One such module is enough.

Each module is one block of a network. An accelerator runs it as a chain: the DMA loads the operands, the array computes the
matrix products, and the vector unit works on their results, which often go back to the array. So the matrix products repeat
from module to module, and what the vector unit does between them should not. An operator that only has steps of these modules
after lowering needs no module. Operators that no network joins are in :mod:`.mixes`. The modules use the forms that a kernel
for an accelerator uses: a softmax or a norm multiplies by a reciprocal.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import inspect
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .formats import Formats, native
from .sizes import AXES, around, usual


@dataclass(frozen=True)
class Example:
    module: type
    inputs: tuple       # a shape, or a function that draws the input from a random generator and the sizes
    sweep: bool         # is it tested with many shapes around a tile?


EXAMPLES: dict[str, Example] = {}


def example(*inputs, sweep=False):
    """Register a module with its inputs. A shape stands for normally distributed numbers."""
    def register(module):
        name = "".join(f"_{c.lower()}" if c.isupper() and i and not module.__name__[i - 1].isupper() else c.lower()
                       for i, c in enumerate(module.__name__))
        if name in EXAMPLES and EXAMPLES[name].module.__module__ != module.__module__:
            raise ValueError(f"there are two modules with the name {name}")
        EXAMPLES[name] = Example(module, inputs, sweep)
        return module
    return register


def shape(dimensions, sizes):
    return tuple(sizes[size] if isinstance(size, str) else size for size in dimensions)


def positions(count):
    return lambda rng, sizes: torch.arange(*shape([count], sizes), dtype=torch.float32)


# region 1. Transformers

@example(("m", "k"), sweep=True)
class MatmulEdges(nn.Module):
    """One matrix product with a bias, in many shapes around a tile."""

    def __init__(self, k, n):
        super().__init__()
        self.layer = nn.Linear(k, n)

    def forward(self, x):
        return self.layer(x)


@example(("tokens", "width"), ("width", "width"), ("width", "width"))
class CachedAttention(nn.Module):
    """One head of attention: new tokens look up the keys and values of a cache. The softmax is written as its kernel
    computes it, between two matrix products."""

    def __init__(self, width):
        super().__init__()
        self.query, self.out, self.scale = nn.Linear(width, width), nn.Linear(width, width, bias=False), width**-0.5

    def forward(self, x, keys, values):
        scores = self.query(x) @ keys.transpose(0, 1) * self.scale
        weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
        weights = weights * weights.sum(dim=-1, keepdim=True).reciprocal()
        return self.out(weights @ values)


@example(("tokens", "width"))
class FeedForward(nn.Module):
    """The feed-forward block of Primer with the norm of Llama: RMS norm, a wider layer, a squared ReLU, and the residual."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(width, hidden, bias=False), nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        mean = x.square().sum(dim=-1, keepdim=True) * (1 / x.shape[-1])
        return x + self.down(torch.relu(self.up(x * torch.rsqrt(mean + 1e-5))).square())


@example(("tokens", "width"))
class ReluFeedForward(nn.Module):
    """The first feed-forward block of transformers: a wider layer with a bias, ReLU, a second layer, and the residual. An
    integer design scales the first result back to its operand format."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x)))


@example(("tokens", "width"))
class GeluFeedForward(nn.Module):
    """The feed-forward block of GPT-2. Its GELU is made of tanh and a cube."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x):
        x = self.up(x)
        return self.down(0.5 * x * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3.0)))))


@example(("tokens", "width"), ("tokens", "width"), ("tokens", "width"))
class RotaryQuery(nn.Module):
    """The queries of Llama: a layer, then a rotation of pairs of features by angles from a table."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)

    def forward(self, x, cos, sin):
        x = self.query(x)
        a, b = x.chunk(2, dim=-1)
        return torch.addcmul(x * cos, torch.cat([-b, a], dim=-1), sin)


@example(positions("tokens"))
class TimeEmbedding(nn.Module):
    """The embedding of the time step in a diffusion model: sines and cosines of many frequencies, then a layer. The
    frequencies are powers of two."""

    def __init__(self, width, hidden):
        super().__init__()
        self.octaves, self.layer = nn.Parameter(-torch.arange(width) * (13 / width)), nn.Linear(hidden, width)

    def forward(self, time):
        angle = torch.outer(time, torch.exp2(self.octaves))
        return self.layer(torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1))

# endregion


# region 2. Vision, signals and losses

@example((1, "width", 8, 8))
class SeparableConv(nn.Module):
    """A block of MobileNet: a depthwise convolution, ReLU, a pointwise convolution, ReLU, and max pooling."""

    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.pointwise = nn.Conv2d(width, width, 1, bias=False)

    def forward(self, x):
        return F.max_pool2d(torch.relu(self.pointwise(torch.relu(self.depthwise(x)))), 2)


@example((1, "width", 8))
class TemporalConv(nn.Module):
    """A block of a temporal convolutional network: a convolution over time, ReLU, and the residual. A design without
    convolutions gets it as a matrix product of padded windows."""

    def __init__(self, width):
        super().__init__()
        self.layer = nn.Conv1d(width, width, 3, padding=1, bias=False)

    def forward(self, x):
        return x + torch.relu(self.layer(x))


@example(("tokens", "width"))
class MelSpectrogram(nn.Module):
    """The input of Whisper: a Fourier transform as two matrix products, the magnitude, the mel bands as a matrix product, a
    logarithm with a lower limit, and silence up to the length of the window."""

    def __init__(self, width):
        super().__init__()
        angle = torch.outer(torch.arange(width), torch.arange(width)) * (torch.pi / width)
        self.cos, self.sin = nn.Parameter(torch.cos(angle)), nn.Parameter(torch.sin(angle))
        self.bands = nn.Parameter(torch.rand(width, width) / width)

    def forward(self, frames):
        real, imaginary = frames @ self.cos, frames @ self.sin
        log = torch.log2(torch.clamp_min(torch.sqrt(real.square() + imaginary.square()) @ self.bands, 1e-6))
        return torch.cat([log, torch.full(log.shape, -20.0, dtype=log.dtype)])


@example(("tokens", "width"), ("width",))
class ObservedLayer(nn.Module):
    """A layer while its quantization is calibrated: an observer keeps the largest magnitude of each feature so far."""

    def __init__(self, width):
        super().__init__()
        self.layer = nn.Linear(width, width)

    def forward(self, x, peak):
        x = self.layer(x)
        return x, torch.maximum(x.abs().amax(dim=0), peak)


@example(("tokens", "width"), ("width", "width"), ("width", "width"))
class NearestNegative(nn.Module):
    """The hardest cases of a contrastive loss: embed the tokens, and find the smallest distance to two groups of negatives."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Linear(width, width, bias=False)

    def forward(self, x, negatives, others):
        x = self.embed(x)
        near, other = (1 - x @ group.transpose(0, 1) for group in (negatives, others))
        return torch.minimum(near.amin(dim=1), other.amin(dim=1))

# endregion


def add_files(files):
    """Run files that register more modules."""
    for number, file in enumerate(files):
        spec = importlib.util.spec_from_file_location(f"merlin_module_tests_{number}", Path(file))
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


def cases(name, tile, sweep=True):
    """{program: sizes} of a module: one program, or one for each shape around a tile. Without ``sweep`` it is one tile."""
    if not EXAMPLES[name].sweep:
        return {name: usual(tile)}
    if not sweep:
        return {name: dict.fromkeys(AXES, tile)}
    return {f"{name}_{label}": sizes for label, sizes in around(tile).items()}


def build(params, *, seed):
    """The programs of an m2m workload: ``params`` has the ``names`` of the modules, the ``tile`` and the ``formats`` of the
    design, whether to ``sweep`` the shapes around the tile, the ``files`` with more modules, and the recipes of the ``mixes``."""
    from m2m.workload import Program

    from .mixes import program as mixed

    add_files(params.get("files", ()))
    programs, formats = [], Formats(**params["formats"])
    for name in params["names"]:
        one = EXAMPLES[name]
        takes = inspect.signature(one.module).parameters
        for program, sizes in cases(name, params["tile"], params["sweep"]).items():
            rng = torch.Generator().manual_seed(seed)
            with torch.random.fork_rng():       # a module keeps its weights and inputs, whichever others are chosen
                torch.manual_seed(seed)
                module = one.module(**{size: sizes[size] for size in takes if size in sizes}).eval()
            inputs = tuple(draw(rng, sizes) if callable(draw) else torch.randn(shape(draw, sizes), generator=rng)
                           for draw in one.inputs)
            programs.append(Program(program, *native(module, inputs, formats)))
    return programs + [Program(name, *mixed(recipe, usual(params["tile"]), formats))
                       for name, recipe in params.get("mixes", {}).items()]
