"""Weight-stationary stencil traversal over byte images and square filters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..formulas import (
    Formula,
    all_of,
    any_of,
    ceil_div,
    implies,
    negate,
    positive_counts,
    select,
    within,
)
from .effects import footprint
from .equations import Bytes, Scalar, walk
from .spatial import FilterTile, PoolWindow, SpatialTile, WindowAxis
from .traversal import ProductLoop
from .visits import VisitAxis

Pair = tuple[Formula, Formula]


@dataclass(frozen=True)
class ImagePlane:
    """A full NHWC image with an optional batch-interleaved layout."""

    base: Formula
    shape: Pair
    channels: Formula
    pitch: Formula
    batch_inner: Formula


@dataclass(frozen=True)
class FilterPlane:
    base: Formula
    side: Formula
    pitch: Formula
    input_outer: Formula
    swap: Formula
    channelwise: Formula = field(default_factory=lambda: Formula.constant(0))


@dataclass(frozen=True)
class Bias:
    base: Formula
    skip: Formula
    element_bytes: int


@dataclass(frozen=True, kw_only=True)
class Pooling:
    bypass: Formula
    image: Pair
    window: PoolWindow
    counter_bits: int

    def limits(self, before: Pair, after: Pair, *, when: Formula) -> Formula:
        bounds = self.window.limits(
            rows=after[0],
            columns=after[1],
            image=self.image,
            counter_bits=self.counter_bits,
            counters=(*before, *after, self.image[1]),
        )
        return select(
            self.bypass,
            all_of(before[0] == after[0], before[1] == after[1]),
            all_of(when, *bounds),
        )


@dataclass(frozen=True, kw_only=True)
class Sampling:
    """Stride and tap dilation with optional twofold expansion or decimation."""

    stride: Formula
    dilation: Formula
    vertical: Pair
    horizontal: Pair
    expand: Formula
    decimate: Formula

    def axes(self, outputs: Pair, taps: Pair) -> tuple[WindowAxis, WindowAxis]:
        return (
            WindowAxis(outputs[0], taps[0], *self.vertical),
            WindowAxis(outputs[1], taps[1], *self.horizontal),
        )

    def unpadded(self) -> tuple[Formula, Formula]:
        return (
            self.vertical[0] + self.vertical[1] == 0,
            self.horizontal[0] + self.horizontal[1] == 0,
        )


@dataclass(frozen=True)
class _Extents:
    """Logical axes in NHWC order followed by the three reduction axes."""

    batches: Formula
    rows: Formula
    columns: Formula
    channels: Formula
    tap_rows: Formula
    tap_columns: Formula
    depth: Formula


@dataclass(frozen=True, kw_only=True)
class Stencil:
    """Read pre-pool samples and write the post-pool extent."""

    tile: Mapping[str, Formula]
    reduction: Mapping[str, Formula]
    before_pool: Pair
    batch: Formula
    inputs: ImagePlane
    weights: FilterPlane
    outputs: ImagePlane
    bias: Bias
    sampling: Sampling
    pool: Pooling
    counter_bits: int
    offset_bits: int
    taps_per_issue: Formula = field(default_factory=lambda: Formula.constant(1))

    @property
    def dimensions(self) -> dict[str, Formula]:
        return {**self.tile, **self.reduction}

    @property
    def axes(self) -> _Extents:
        return _Extents(*map(Formula.symbol, self.dimensions))

    def __post_init__(self) -> None:
        if len(self.tile) != 4 or len(self.reduction) != 3 or self.tile.keys() & self.reduction.keys():
            raise ValueError("expected four output and three distinct reduction axes")
        if not all(name.isidentifier() for name in self.dimensions):
            raise ValueError("expected named stencil axes")
        if not 1 <= self.offset_bits <= 64 or not 1 <= self.counter_bits <= 64 or self.bias.element_bytes < 1:
            raise ValueError("invalid counter, address or bias width")
        if not all(isinstance(n, Formula) for n in self.dimensions.values()):
            raise TypeError("expected symbolic window dimensions")

    def pointwise_stride(self, stride: int) -> Formula:
        """An unpadded 1×1 sampling step without expansion, pooling or batch interleaving."""
        sample = self.sampling
        return all_of(
            sample.stride == stride, self.weights.side == 1, self.pool.bypass,
            negate(sample.expand), negate(self.inputs.batch_inner), *sample.unpadded(),
        )

    def visits(self, lanes: int) -> tuple[VisitAxis, ...]:
        """Traverse output groups, filter rows, filter columns and input groups, in that order."""
        if type(lanes) is not int or lanes < 1:
            raise ValueError("expected a positive number of lanes")
        v, s, inner = self.axes, self.sampling, self.inputs.batch_inner
        h = select(self.pool.bypass, v.rows, self.before_pool[0])
        w = select(self.pool.bypass, v.columns, self.before_pool[1])
        y, x = s.axes((h, w), (v.tap_rows, v.tap_columns))
        batches = select(inner, ceil_div(v.batches, lanes), v.batches)
        columns = select(inner, w, ceil_div(w, lanes))
        return (
            VisitAxis(ceil_div(v.channels, lanes), (batches,)),
            VisitAxis(v.tap_rows, y.visits(s.expand, h)),
            VisitAxis(ceil_div(v.tap_columns, self.taps_per_issue), x.visits(s.expand, columns, lanes)),
            VisitAxis(ceil_div(v.depth, lanes), (Formula.constant(1),)),
        )

    def group_limits(self, lanes: int) -> tuple[Formula, ...]:
        """Only pack adjacent taps within one channel group. A planar filter has one channel pair."""
        v, s, inner = self.axes, self.sampling, self.inputs.batch_inner
        packed = all_of(negate(s.expand), negate(s.decimate), negate(inner),
                        s.dilation == 1, v.depth * self.taps_per_issue <= lanes)
        channelwise = all_of(v.depth == 1, v.channels == 1, negate(self.weights.input_outer),
                             negate(self.weights.swap))
        return (
            self.taps_per_issue > 0, implies(self.taps_per_issue > 1, packed),
            implies(self.weights.channelwise, channelwise),
        )

    def stationary(
        self,
        *,
        source: str,
        lanes: int,
        store_pitch: Formula,
        pool_when: Formula,
        decimate_when: Formula,
        layout_limits: tuple[Formula, ...],
        overwrites: Mapping[str, Scalar],
    ) -> ProductLoop:
        limits = self.group_limits(lanes)
        v = self.axes
        image, kernel, out, s = self.inputs, self.weights, self.outputs, self.sampling
        oh, ow = self.before_pool
        axes = s.axes(self.before_pool, (v.tap_rows, v.tap_columns))
        spacing = 1 + s.expand + s.decimate
        h, w = (axis.span(s.stride, s.dilation) for axis in axes)
        height, width = (axis.samples(s.stride, s.dilation, spacing) for axis in axes)
        channels = image.channels, out.channels
        valid = all_of(
            *limits,
            s.stride > 0,
            s.dilation > 0,
            self.pool.limits(self.before_pool, (v.rows, v.columns), when=pool_when),
            *layout_limits,
            implies(image.batch_inner, v.batches == self.batch),
            implies(s.decimate, decimate_when),
            implies(s.expand, s.stride == 1),
            *within((height, width, v.batches), (*image.shape, self.batch)),
            *within(self.before_pool, out.shape),
            *within((v.tap_rows, v.tap_columns), (kernel.side, kernel.side)),
            *within((v.depth, v.channels), channels),
            v.depth <= image.pitch,
            implies(negate(kernel.channelwise), v.channels <= kernel.pitch),
            v.channels <= out.pitch,
            *positive_counts(
                self.counter_bits,
                height,
                width,
                h,
                w,
                oh,
                ow,
                v.batches,
                v.channels,
                v.depth,
                v.tap_rows,
                v.tap_columns,
                v.rows,
                v.columns,
            ),
        )
        limit = 1 << self.offset_bits
        inputs = SpatialTile(v.batches, height, width, v.depth)
        filters = FilterTile(v.tap_rows, v.tap_columns, v.depth, v.channels)
        outputs = SpatialTile(v.batches, v.rows, v.columns, v.channels)
        activation = inputs.activation(
            "input",
            image.base,
            image=image.shape,
            pitch=image.pitch,
            batch_inner=image.batch_inner,
            batch_pitch=self.batch,
            step=1 + s.decimate,
            limit=limit,
        )
        weights = filters.read(
            "weights",
            kernel.base,
            side=kernel.side,
            channels=(select(kernel.channelwise, 1, image.channels), out.channels),
            pitch=select(kernel.channelwise, 1, kernel.pitch),
            input_outer=kernel.input_outer,
            swap=kernel.swap,
            limit=limit,
        )
        bias = walk(
            "bias",
            self.bias.base,
            width=Bytes(v.channels * self.bias.element_bytes),
            when=all_of(negate(self.bias.skip), self.bias.base != 0),
        )
        pitch = select(out.batch_inner, self.batch * out.channels, out.pitch)
        bypass, pooled = self.pool.bypass, self.pool.image
        result = outputs.result(
            "output",
            out.base,
            pitch=pitch,
            batch_inner=out.batch_inner,
            batch_pitch=out.channels,
            image=(
                select(bypass, out.shape[0], pooled[0]),
                select(bypass, out.shape[1], pooled[1]),
            ),
            requires=any_of(negate(bypass), store_pitch == pitch),
            limit=limit,
        )
        h = select(self.pool.bypass, v.rows, oh)
        w = select(self.pool.bypass, v.columns, ow)
        expanded = all_of(negate(s.decimate), negate(image.batch_inner), s.stride == 1, s.dilation == 1)
        return ProductLoop(
            source=source,
            dimensions=self.dimensions,
            counts=self.visits(lanes),
            when=all_of(*limits, h > 0, w > 0, implies(s.expand, expanded)),
            overwrites=dict(overwrites),
            reads=footprint(activation, weights, bias, requires=valid),
            writes=footprint(result, requires=valid),
        )
