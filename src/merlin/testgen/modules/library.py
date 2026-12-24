"""Small PyTorch modules from real networks. Together they emit the ATen operators that accelerators compute.

To add one, write the module and put ``@example`` with its inputs above it. Nothing else has to be declared: which
operators and computations it emits is measured (:mod:`merlin.testgen.modules.scope`). A module in a file of its own is
added with ``merlin design module-tests --modules FILE``.

A dimension of an input is a number or the name of a size: ``width`` is one tile of the design, and ``tokens`` is a few rows.
The constructor gets the sizes that it has parameters for. With ``sweep``, a module is a matrix product with the sizes ``m``,
``k`` and ``n``, and is tested with many shapes around a tile (:mod:`merlin.testgen.modules.sizes`). One such module is enough.

A module has a few operators that belong together, so that a failure says where to look. The modules use the forms that a
kernel for an accelerator uses: a softmax or a norm multiplies by a reciprocal instead of dividing.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import inspect
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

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


def int8(*dimensions):
    return lambda rng, sizes: torch.randint(-128, 128, shape(dimensions, sizes), dtype=torch.int8, generator=rng)


def positions(count):
    return lambda rng, sizes: torch.arange(*shape([count], sizes), dtype=torch.float32)


# region 1. Matrix products

@example(("m", "k"), sweep=True)
class MatmulEdges(nn.Module):
    """One matrix product with a bias, in many shapes around a tile."""

    def __init__(self, k, n):
        super().__init__()
        self.layer = nn.Linear(k, n)

    def forward(self, x):
        return self.layer(x)


@example(("tokens", "width"))
class LoraLinear(nn.Module):
    """A layer with a low-rank adapter next to its matrix (LoRA). The rank is one tile."""

    def __init__(self, width):
        super().__init__()
        self.base = nn.Linear(width, 2 * width)
        self.narrow, self.wide = (nn.Parameter(torch.randn(width, size) / width) for size in (width, 2 * width))

    def forward(self, x):
        return torch.addmm(self.base(x), x @ self.narrow, self.wide)


@example(("tokens", "width"), ("width",), ("width",))
class FastWeights(nn.Module):
    """A matrix that remembers a key and its value (Hebbian learning), and answers a few queries."""

    def __init__(self, width):
        super().__init__()
        self.memory = nn.Parameter(torch.randn(width, width) * width**-0.5)

    def forward(self, query, key, value):
        return query @ (self.memory + torch.outer(key, value) * 0.5)


@example(("tokens", "width"))
class ReluAttention(nn.Module):
    """Self-attention with one head and ReLU in place of the softmax, as in recent vision transformers."""

    def __init__(self, width):
        super().__init__()
        self.qkv, self.out, self.scale = nn.Linear(width, 3 * width), nn.Linear(width, width), width**-0.5

    def forward(self, x):
        query, key, value = self.qkv(x).chunk(3, dim=-1)
        weights = torch.relu(query @ key.transpose(0, 1) * self.scale) * (1 / len(x))
        return self.out(weights @ value)

# endregion


# region 2. Transformers

@example(("tokens", "width"))
class SoftmaxHead(nn.Module):
    """A classifier. The softmax is written as its kernel computes it."""

    def __init__(self, width):
        super().__init__()
        self.head = nn.Linear(width, width)

    def forward(self, x):
        x = self.head(x)
        x = torch.exp(x - x.amax(dim=-1, keepdim=True))
        return x * x.sum(dim=-1, keepdim=True).reciprocal()


@example(("tokens", "width"))
class RmsNorm(nn.Module):
    """The norm of Llama: divide each row by the root of its mean square."""

    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x):
        mean = x.square().sum(dim=-1, keepdim=True) * (1 / x.shape[-1])
        return x * torch.rsqrt(mean + 1e-5) * self.scale


@example(("tokens", "width"))
class GatedFeedForward(nn.Module):
    """A feed-forward layer with a ReLU gate (ReGLU), and the residual."""

    def __init__(self, width):
        super().__init__()
        self.gate, self.up, self.down = (nn.Linear(*size, bias=False) for size in (
            (width, 2 * width), (width, 2 * width), (2 * width, width)))

    def forward(self, x):
        return x + self.down(torch.relu(self.gate(x)) * self.up(x))


@example(("tokens", "width"))
class GatedLinear(nn.Module):
    """A gated linear unit (GLU), as in Conformer: half of the features go through a sigmoid and scale the other half."""

    def __init__(self, width):
        super().__init__()
        self.layer = nn.Linear(width, 2 * width)

    def forward(self, x):
        return F.glu(self.layer(x))


@example(("tokens", "width"))
class SquaredRelu(nn.Module):
    """The activation of Primer after a layer."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)

    def forward(self, x):
        return torch.relu(self.up(x)) ** 2 * 0.5


@example(("tokens", "width"))
class TanhGelu(nn.Module):
    """The activation of GPT-2 after a layer: a GELU made of tanh and a cube."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)

    def forward(self, x):
        x = self.up(x)
        return 0.5 * x * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3.0))))


@example(positions("tokens"))
class RotaryAngles(nn.Module):
    """The angles of a rotary position embedding. The frequencies are powers of two."""

    def __init__(self, width):
        super().__init__()
        self.octaves = nn.Parameter(-torch.arange(width) * (13 / width))

    def forward(self, position):
        angle = torch.outer(position, torch.exp2(self.octaves))
        return torch.cos(angle), torch.sin(angle)


@example(("tokens", "width"), ("tokens", "width"), ("tokens", "width"))
class RotateHalf(nn.Module):
    """Rotate pairs of features by the angles of a rotary position embedding, as Hugging Face writes it."""

    def forward(self, x, cos, sin):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-b, a], dim=-1) * sin


@example(("tokens", "width"), ("tokens", "width"))
class LayerScale(nn.Module):
    """A residual with one scale for each channel, as in ConvNeXt and DINOv2."""

    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.full((width,), 0.5))

    def forward(self, x, change):
        return torch.addcmul(x, self.scale, change)

# endregion


# region 3. Vision

@example((1, "width", 8, 8))
class ConvPool(nn.Module):
    """A layer of VGG: a convolution, ReLU and max pooling."""

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return F.max_pool2d(torch.relu(self.conv(x)), 2)


@example((1, "width", 4, 4))
class SeparableConv(nn.Module):
    """A depthwise and a pointwise convolution, as in MobileNet."""

    def __init__(self, width):
        super().__init__()
        self.depthwise, self.pointwise = nn.Conv2d(width, width, 3, padding=1, groups=width), nn.Conv2d(width, width, 1)

    def forward(self, x):
        return self.pointwise(torch.relu(self.depthwise(x)))


@example((1, "width", 4, 4))
class SqueezeExcite(nn.Module):
    """Scale each channel by a gate that is computed from the mean of all channels."""

    def __init__(self, width):
        super().__init__()
        self.squeeze, self.excite = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        mean = x.sum(dim=(2, 3)) * (1 / 16)
        return x * torch.sigmoid(self.excite(torch.relu(self.squeeze(mean))))[:, :, None, None]


@example((1, "width", 4, 4), (1, "width", 2, 2))
class PyramidFusion(nn.Module):
    """A feature pyramid: enlarge the coarse features and add them to the fine ones."""

    def __init__(self, width):
        super().__init__()
        self.lateral = nn.Conv2d(width, width, 1)

    def forward(self, fine, coarse):
        return self.lateral(fine) + F.interpolate(coarse, scale_factor=2.0, mode="nearest")


@example((1, "width", 4, 4))
class SegmentationHead(nn.Module):
    """The end of a segmentation network: a convolution, and a smooth enlargement to the size of the image."""

    def __init__(self, width):
        super().__init__()
        self.classes = nn.Conv2d(width, width, 3, padding="same")

    def forward(self, x):
        return F.interpolate(self.classes(x), scale_factor=2.0, mode="bilinear")


@example(("tokens", "width"))
class PointFeatures(nn.Module):
    """PointNet: the same layer for every point, batch norm, and the largest value of each feature."""

    def __init__(self, width):
        super().__init__()
        self.layer, self.norm = nn.Linear(width, width), nn.BatchNorm1d(width)

    def forward(self, points):
        return torch.relu(self.norm(self.layer(points))).amax(dim=0)

# endregion


# region 4. Signals

@example(("tokens", "width"), ("tokens", "width"))
class MelFilter(nn.Module):
    """The power of a spectrum, summed over the bands that people hear."""

    def __init__(self, width):
        super().__init__()
        self.filters = nn.Parameter(torch.rand(width, width) / width)

    def forward(self, real, imaginary):
        return (real.square() + imaginary.square()) @ self.filters


@example(("tokens", "width"))
class LogCompress(nn.Module):
    """The input stage of Whisper: a logarithm, a limited range, and silence at the end."""

    def forward(self, mel):
        log = torch.log2(torch.clamp_min(mel, 1e-6))
        log = (torch.maximum(log, log.amax() - 8) + 4) * 0.25
        return torch.cat([log, torch.full(log.shape, -1.0)])


@example((1, "width", 8))
class TemporalConv(nn.Module):
    """A convolution over time, ReLU and pooling, as in keyword models."""

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding="same")

    def forward(self, x):
        return F.max_pool1d(torch.relu(self.conv(x)), 2)


@example(("tokens", "width"), ("tokens", 1))
class PeakNorm(nn.Module):
    """Scale each row of a signal to its peak so far."""

    def forward(self, x, peak):
        peak = torch.maximum(x.abs().amax(dim=-1, keepdim=True), peak)
        return x * torch.clamp_min(peak, 1e-3).reciprocal()


@example(("tokens", "width"))
class DeltaFeatures(nn.Module):
    """How a signal changes from row to row, with both signs apart (CReLU)."""

    def forward(self, x):
        change = torch.diff(x, dim=0)
        return torch.cat([torch.relu(change), torch.relu(-change)], dim=-1)


@example(("tokens", "width"))
class MinMaxScale(nn.Module):
    """Bring a signal to the range from 0 to 1, as before a quantization."""

    def forward(self, x):
        low, high = torch.aminmax(x)
        return (x - low) * (high - low).reciprocal()

# endregion


# region 5. Losses

@example(("tokens", "width"), ("tokens", "width"))
class PairwiseDistance(nn.Module):
    """The distance between all pairs of rows, from their squares and one matrix product."""

    def forward(self, a, b):
        squares = a.square().sum(dim=1, keepdim=True) + b.square().sum(dim=1) - 2 * (a @ b.transpose(0, 1))
        return torch.sqrt(torch.relu(squares) + 1e-3)


@example(("tokens", "width"), ("tokens", "width"), ("tokens", "width"))
class HardMining(nn.Module):
    """The hardest cases of a triplet loss: the furthest positive, and the nearest of two groups of negatives."""

    def forward(self, positive, negative, other):
        nearest = torch.minimum(negative.amin(dim=1), other.amin(dim=1))
        return torch.relu(positive.amax(dim=1) - nearest + 1)


@example(("tokens", "width"), ("tokens", "width"), ("tokens", "width"), ("tokens", "width"))
class TranslationLoss(nn.Module):
    """TransE: a relation moves the first entity to the second one, and further away from a wrong one."""

    def forward(self, head, relation, tail, wrong):
        moved = head + relation
        right, wrong = ((moved - entity).square().sum(dim=1) for entity in (tail, wrong))
        return F.margin_ranking_loss(wrong, right, torch.ones(len(head)), margin=1.0, reduction="none")

# endregion


# region 6. Low precision

def narrow(x, scale):
    return torch.clamp(torch.round(x.float() * scale), -128, 127).to(torch.int8)


@example(int8("tokens", "width"))
class IntegerLinear(nn.Module):
    """An int8 matrix product with an int32 bias and ReLU, scaled back to int8."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("weight", torch.randint(-128, 128, (width, width), dtype=torch.int8))
        self.register_buffer("bias", torch.randint(-1000, 1000, (width,), dtype=torch.int32))

    def forward(self, x):
        return narrow(torch.relu(x.int() @ self.weight.int() + self.bias), 1 / 1024)


@example(int8("tokens", "width"), int8("tokens", "width"))
class IntegerResidual(nn.Module):
    """The sum of two int8 tensors, scaled back to int8."""

    def forward(self, x, residual):
        return narrow(x.int() + residual.int(), 0.5)


@example(("tokens", "width"))
class Float8Linear(nn.Module):
    """A layer whose input and weight are stored as FP8 numbers with one scale each. PyTorch does not limit a number that
    is too large for FP8, so the module does."""

    def __init__(self, width):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.randn(width, width) * width**-0.5), nn.Parameter(torch.ones(width))

    @staticmethod
    def stored(x, scale):
        return torch.clamp(x * (1 / scale), -448, 448).to(torch.float8_e4m3fn).float() * scale

    def forward(self, x):
        return self.stored(x, 1 / 16) @ self.stored(self.weight, 1 / 256) + self.bias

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
    """The programs of an m2m workload: ``params`` has the ``names`` of the modules, the ``tile`` of the design, whether to
    ``sweep`` the shapes around it, and the ``files`` with more modules."""
    from m2m.workload import Program

    add_files(params.get("files", ()))
    programs = []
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
            programs.append(Program(program, module.requires_grad_(False), inputs))
    return programs
