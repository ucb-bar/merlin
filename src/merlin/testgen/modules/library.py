"""PyTorch modules for transformer, vision, signal processing and loss functions.
Register a module with @example and give one shape per input. The constructor
can ask for width, hidden or tokens. A sweep varies m, k and n independently.

Adapted from Graham Anderson, feat/compiler-from-spec at 14cb00f0ff.
"""

from __future__ import annotations

import importlib.util
import inspect
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .formats import Formats, native
from .sizes import AXES, around, usual


@dataclass(frozen=True)
class Example:
    """A module to test. ``computes`` names operations of a design that it computes with several PyTorch calls (``scope.CALLS``)."""

    module: type
    inputs: tuple       # a shape, or a function that draws the input from a random generator and the sizes
    sweep: bool         # is it tested with many shapes around a tile?
    computes: tuple = ()


EXAMPLES: dict[str, Example] = {}


def example(*inputs, sweep=False, computes=()):
    """Register a module with its inputs. A shape stands for normally distributed numbers."""
    def register(module):
        name = "".join(f"_{c.lower()}" if c.isupper() and i and not module.__name__[i - 1].isupper() else c.lower()
                       for i, c in enumerate(module.__name__))
        if name in EXAMPLES and EXAMPLES[name].module.__module__ != module.__module__:
            raise ValueError(f"there are two modules with the name {name}")
        EXAMPLES[name] = Example(module, inputs, sweep, tuple(computes))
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
class HalfStepFeedForward(nn.Module):
    """The first half of a block of Conformer: a feed-forward block that counts half. One half is exact
    in every format, so a vector unit that rounds as PyTorch does computes the multiply bit for bit."""

    def __init__(self, width, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(width, hidden, bias=False), nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return 0.5 * self.down(torch.relu(self.up(x)))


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


@example((1, "width", 8, 8), (1, "width", 8, 8), computes=("saturating_sum",))
class QuantizedResidual(nn.Module):
    """The end of a quantized block of ResNet: the sum of two images, which are read as int8 and kept inside of int8."""

    def forward(self, x, shortcut):
        x, shortcut = (image.to(torch.int8).to(torch.int32) for image in (x, shortcut))
        return torch.clamp(x + shortcut, -128, 127).to(torch.int8)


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


def registry(files):
    """Load trusted extensions for one request without polluting subsequent captures."""
    saved = EXAMPLES.copy()
    try:
        for number, file in enumerate(files):
            spec = importlib.util.spec_from_file_location(f"merlin_module_tests_{number}", Path(file))
            if spec is None or spec.loader is None:
                raise ValueError(f"cannot import {file}")
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        return EXAMPLES.copy()
    finally:
        EXAMPLES.clear()
        EXAMPLES.update(saved)


def cases(name, mkn, sweep=True, *, sizes=None, examples=EXAMPLES):
    """{program: sizes} of a module: one program, or one for each shape around a tile. Without ``sweep`` it is one tile.
    ``sizes`` replaces the usual ones."""
    if sizes:
        return {name: sizes}
    if not examples[name].sweep:
        return {name: usual(max(mkn))}
    if not sweep:
        return {name: dict(zip(AXES, mkn, strict=True))}
    return {f"{name}_{label}": sizes for label, sizes in around(mkn).items()}


def instantiate(one, sizes, *, seed):
    """A module and its inputs as FP32 numbers, which are the same whichever others are chosen."""
    rng, takes = torch.Generator().manual_seed(seed), inspect.signature(one.module).parameters
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        made = one.module(**{size: sizes[size] for size in takes if size in sizes}).eval()
    return made, tuple(draw(rng, sizes) if callable(draw) else torch.randn(shape(draw, sizes), generator=rng) for draw in one.inputs)


def build(params, *, seed):
    """Build the selected modules with deterministic weights and inputs."""
    from m2m.workload import Program

    examples = registry(params.get("files", ()))
    formats = Formats(**params["formats"])

    return [Program(program, *native(*instantiate(examples[name], sizes, seed=seed), formats)) for name in params["names"]
            for program, sizes in cases(name, params["mkn"], params["sweep"], sizes=params.get("sizes"), examples=examples).items()]
