"""Small PyTorch modules from real networks. Together they emit the ATen operators that accelerators compute, and every design
is tested with all of them.

To add one, write the module and put ``@example`` with its inputs above it. Nothing else has to be declared: which
operators and computations it emits is measured (:mod:`merlin.testgen.modules.scope`). A module in a file of its own is
added with ``merlin design module-tests --modules FILE``.

A module is written for any number format. :mod:`.formats` makes it start in the formats of a design and compute in them, so it
holds no conversions itself.

A dimension of an input is a number or the name of a size: ``width`` is one tile of the design, ``hidden`` is two, and
``tokens`` is a few rows. The constructor gets the sizes that it has parameters for. With ``sweep``, a module is a matrix
product with the sizes ``m``, ``k`` and ``n``, and is tested with many shapes around a tile
(:mod:`merlin.testgen.modules.sizes`). One such module is enough.

Each module is one part of a block of a network: a matrix product and what the vector unit does with its result, or only the
second. A module with ``needs`` is only for the designs that have this computation, since the others would leave all that it adds to the host.
Any other module that a design cannot run without the host is not left out, but it may be worth splitting: with one step that the
host computes, a smaller module still tests the others on the device. Products that read each other's results are in one module,
since many designs need the host to convert the value in between. An operator that only has steps of these modules after lowering
needs no module. Operators that no network joins are in :mod:`.mixes`. The modules use the forms that a kernel for an accelerator
uses: a softmax or a norm multiplies by a reciprocal.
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
    needs: str = ""     # a computation that a design has to have for it


EXAMPLES: dict[str, Example] = {}


def example(*inputs, sweep=False, needs=""):
    """Register a module with its inputs. A shape stands for normally distributed numbers."""
    def register(module):
        name = "".join(f"_{c.lower()}" if c.isupper() and i and not module.__name__[i - 1].isupper() else c.lower()
                       for i, c in enumerate(module.__name__))
        if name in EXAMPLES and EXAMPLES[name].module.__module__ != module.__module__:
            raise ValueError(f"there are two modules with the name {name}")
        EXAMPLES[name] = Example(module, inputs, sweep, needs)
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


@example(("tokens", "width"), ("width", "width"))
class AttentionScores(nn.Module):
    """How well new tokens match the keys of a cache: a product of two inputs, scaled."""

    def __init__(self, width):
        super().__init__()
        self.scale = width**-0.5

    def forward(self, queries, keys):
        return queries @ keys.transpose(0, 1) * self.scale


@example(("tokens", "width"))
class Softmax(nn.Module):
    """The weights of an attention, written as the kernel of a softmax computes them."""

    def forward(self, scores):
        weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
        return weights * weights.sum(dim=-1, keepdim=True).reciprocal()


@example(("tokens", "width"))
class RmsNorm(nn.Module):
    """The norm of Llama: each token is divided by the root of its mean square."""

    def forward(self, x):
        mean = x.square().sum(dim=-1, keepdim=True) * (1 / x.shape[-1])
        return x * torch.rsqrt(mean + 1e-5)


@example(("tokens", "width"))
class SquaredReluLayer(nn.Module):
    """The first half of the feed-forward block of Primer: a wider layer and a squared ReLU."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up = nn.Linear(width, hidden, bias=False)

    def forward(self, x):
        return torch.relu(self.up(x)).square()


@example(("tokens", "width"))
class ReluFeedForward(nn.Module):
    """The first feed-forward block of transformers: a wider layer with a bias, ReLU, a second layer, and the residual. The only
    module in which a product reads the result of another one, so that result goes back to the format of the operands."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x)))


@example(("tokens", "width"))
class GeluLayer(nn.Module):
    """The first half of the feed-forward block of GPT-2: a wider layer and a GELU made of tanh and a cube."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up = nn.Linear(width, hidden)

    def forward(self, x):
        x = self.up(x)
        return 0.5 * x * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3.0))))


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
class TimeFeatures(nn.Module):
    """The time step in a diffusion model as sines and cosines of many frequencies, which are powers of two."""

    def __init__(self, width):
        super().__init__()
        self.octaves = nn.Parameter(-torch.arange(width) * (13 / width))

    def forward(self, time):
        angle = torch.outer(time, torch.exp2(self.octaves))
        return torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1)

# endregion


# region 2. Vision, signals and losses

@example((1, "width", 8, 8))
class DepthwiseConv(nn.Module):
    """The first half of a block of MobileNet: a convolution of each channel, and ReLU."""

    def __init__(self, width):
        super().__init__()
        self.layer = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)

    def forward(self, x):
        return torch.relu(self.layer(x))


@example((1, "width", 8, 8))
class PointwiseConv(nn.Module):
    """The second half of a block of MobileNet: a convolution across the channels, and ReLU."""

    def __init__(self, width):
        super().__init__()
        self.layer = nn.Conv2d(width, width, 1, bias=False)

    def forward(self, x):
        return torch.relu(self.layer(x))


@example((1, "width", 8, 8))
class MaxPool(nn.Module):
    """The largest of each two by two pixels."""

    def forward(self, x):
        return F.max_pool2d(x, 2)


@example((1, 3, 32, 32))
class ImageStem(nn.Module):
    """The first layers of ResNet: a convolution with a stride, ReLU, pooling with padding, and the next convolution."""

    def __init__(self, width):
        super().__init__()
        self.first, self.next = nn.Conv2d(3, width, 7, stride=2, padding=3, bias=False), nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return self.next(F.max_pool2d(torch.relu(self.first(x)), 3, stride=2, padding=1))


@example((1, "width", 8, 8))
class InvertedResidual(nn.Module):
    """A block of MobileNetV2: more channels, a convolution of each channel, fewer channels, and the input added."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up, self.down = nn.Conv2d(width, hidden, 1), nn.Conv2d(hidden, width, 1, bias=False)
        self.each = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)

    def forward(self, x):
        return x + self.down(torch.relu(self.each(torch.relu(self.up(x)))))


@example((1, "width", 8, 8), needs="pooling_nhwc_mean")
class ResidualHead(nn.Module):
    """The end of ResNet: a block of two convolutions with its input added, the average of each channel, and the classes."""

    def __init__(self, width):
        super().__init__()
        self.first, self.second = (nn.Conv2d(width, width, 3, padding=1) for _ in range(2))
        self.classes = nn.Linear(width, 10)

    def forward(self, x):
        x = torch.relu(x + self.second(torch.relu(self.first(x))))
        return self.classes(F.adaptive_avg_pool2d(x, 1).flatten(1))


@example((1, "width", 9, 9), needs="pooling_nhwc_mean")
class AverageDown(nn.Module):
    """The shortcut of ResNet-D and the pooling of Inception: averages of windows, without and with zeros around the image."""

    def __init__(self, width, hidden):
        super().__init__()
        self.layer = nn.Conv2d(width, hidden, 1, bias=False)

    def forward(self, x):
        return self.layer(F.avg_pool2d(x, 2)), F.avg_pool2d(x, 3, stride=1, padding=1)


@example((1, "width", 8))
class TemporalConv(nn.Module):
    """A layer of a temporal convolutional network: a convolution over time and ReLU. A design without convolutions gets it as
    a matrix product of padded windows."""

    def __init__(self, width):
        super().__init__()
        self.layer = nn.Conv1d(width, width, 3, padding=1, bias=False)

    def forward(self, x):
        return torch.relu(self.layer(x))


@example(("tokens", "width"))
class Magnitudes(nn.Module):
    """The strength of each frequency, from the input of Whisper: a Fourier transform as two matrix products."""

    def __init__(self, width):
        super().__init__()
        angle = torch.outer(torch.arange(width), torch.arange(width)) * (torch.pi / width)
        self.cos, self.sin = nn.Parameter(torch.cos(angle)), nn.Parameter(torch.sin(angle))

    def forward(self, frames):
        real, imaginary = frames @ self.cos, frames @ self.sin
        return torch.sqrt(real.square() + imaginary.square())


@example(("tokens", "width"))
class LogMel(nn.Module):
    """The mel bands of Whisper as a matrix product, a logarithm with a lower limit, and silence up to the length of the
    window."""

    def __init__(self, width):
        super().__init__()
        self.bands = nn.Parameter(torch.rand(width, width) / width)

    def forward(self, magnitudes):
        log = torch.log2(torch.clamp_min(magnitudes @ self.bands, 1e-6))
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
    """The hardest cases of a contrastive loss: the smallest distance of each token to two groups of negatives."""

    def forward(self, x, negatives, others):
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
    design, whether to ``sweep`` the shapes around the tile, the ``files`` with more modules, and the recipes of the ``mixes``, of the
    ``moves``, of the modules that are ``appended`` and of the ``memory_strain``."""
    from m2m.workload import Program

    from . import moves, strain
    from .appended import Appended
    from .mixes import program as mixed

    add_files(params.get("files", ()))
    formats = Formats(**params["formats"])

    def module(name, sizes):
        """A module and its inputs, which are the same whichever others are chosen."""
        one, rng = EXAMPLES[name], torch.Generator().manual_seed(seed)
        takes = inspect.signature(one.module).parameters
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            made = one.module(**{size: sizes[size] for size in takes if size in sizes}).eval()
        inputs = tuple(draw(rng, sizes) if callable(draw) else torch.randn(shape(draw, sizes), generator=rng) for draw in one.inputs)
        return native(made, inputs, formats)

    def append(recipe):
        made, inputs = module(recipe["module"], *cases(recipe["module"], params["tile"], sweep=False).values())
        return Appended(made, inputs, recipe, formats), inputs

    def make(kind, recipe):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return kinds[kind](recipe)

    kinds = {"mixes": lambda recipe: mixed(recipe, usual(params["tile"]), formats), "moves": lambda recipe: moves.program(recipe, formats),
             "appended": append, "memory_strain": lambda recipe: strain.program(recipe, formats)}
    return [Program(program, *module(name, sizes)) for name in params["names"]
            for program, sizes in cases(name, params["tile"], params["sweep"]).items()] + [
        Program(name, *make(kind, recipe)) for kind in kinds for name, recipe in params.get(kind, {}).items()]
