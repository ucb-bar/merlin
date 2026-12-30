"""Spatial traversal of sampled images and filters. All pitches here count bytes."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula, all_of, any_of, ceil_div, select
from ..views import Record
from .equations import Axis, Bytes, walk


@dataclass(frozen=True)
class WindowAxis:
    """An axis of a stencil whose controller fetches one full stride per output."""

    outputs: Formula
    taps: Formula
    before: Formula
    after: Formula

    def span(self, stride: Formula, dilation: Formula) -> Formula:
        return self.outputs * stride + (self.taps - 1) * dilation

    def samples(self, stride: Formula, dilation: Formula, spacing: Formula) -> Formula:
        return ceil_div(self.span(stride, dilation) - self.before - self.after, spacing)

    def visits(self, expanded: Formula, ordinary: Formula, lanes: int = 1) -> tuple[Formula, ...]:
        """Under twofold expansion only outputs of matching parity consume a tap."""
        if type(lanes) is not int or lanes < 1:
            raise ValueError("expected a positive number of lanes")
        return tuple(select(expanded, ceil_div((self.outputs + 1 - (self.before + tap) % 2) // 2, lanes), ordinary)
                     for tap in (0, 1))

    def active_taps(self, expanded: Formula) -> Formula:
        """With alternate zero samples a singleton output visits one tap parity."""
        return select(all_of(expanded, self.outputs == 1), (self.taps + 1 - self.before % 2) // 2, self.taps)

    def equal_parity_groups(self, lanes: int = 1) -> Formula:
        """Both parity classes occupy the same number of groups, or only one is active."""
        if type(lanes) is not int or lanes < 1:
            raise ValueError("expected a positive number of lanes")
        even = self.outputs % 2 == 0 if lanes == 1 else self.outputs % (2 * lanes) != 1
        return any_of(self.outputs == 1, even)


@dataclass(frozen=True)
class SpatialTile:
    """A logical batch of tiles with one byte per channel."""

    batches: Formula
    rows: Formula
    columns: Formula
    channels: Formula

    def activation(
        self,
        name: str,
        base: Formula,
        *,
        image: tuple[Formula, Formula],
        pitch: Formula,
        batch_inner: Formula,
        batch_pitch: Formula,
        step: Formula,
        limit: int,
    ) -> Record:
        """Select between batch-major NHWC and channel-major CHWN."""
        height, width = image
        planes = select(batch_inner, self.channels, self.batches)
        inner = select(batch_inner, self.batches, self.channels)
        pixel = select(batch_inner, batch_pitch, pitch)
        line = width * pixel
        return walk(
            name,
            base,
            Axis(planes, Bytes(height * line)),
            Axis(self.rows, Bytes(step * line)),
            Axis(self.columns, Bytes(step * pixel)),
            width=Bytes(inner),
            when=base != 0,
            requires=planes * height * line < limit,
        )

    def result(
        self,
        name: str,
        base: Formula,
        *,
        image: tuple[Formula, Formula],
        pitch: Formula,
        batch_inner: Formula,
        batch_pitch: Formula,
        limit: int,
        requires: Formula,
    ) -> Record:
        """Write contiguous channel vectors. Interleaved batches share one plane."""
        height, width = image
        line = width * pitch
        plane = height * line
        return walk(
            name,
            base,
            Axis(self.batches, Bytes(select(batch_inner, batch_pitch, plane))),
            Axis(self.rows, Bytes(line)),
            Axis(self.columns, Bytes(pitch)),
            width=Bytes(self.channels),
            when=base != 0,
            requires=all_of(requires, select(batch_inner, 1, self.batches) * plane < limit),
        )


@dataclass(frozen=True)
class FilterTile:
    """A filter tile selectable between HWIO, IHWO and HWOI layouts."""

    rows: Formula
    columns: Formula
    inputs: Formula
    outputs: Formula

    def read(
        self,
        name: str,
        base: Formula,
        *,
        side: Formula,
        channels: tuple[Formula, Formula],
        pitch: Formula,
        input_outer: Formula,
        swap: Formula,
        limit: int,
    ) -> Record:
        cin, cout = channels
        column = select(input_outer, cout, cin * select(swap, cout, pitch))
        channel = select(input_outer, side * side * cout, select(swap, cin, pitch))
        return walk(
            name,
            base,
            Axis(self.rows, Bytes(side * column)),
            Axis(self.columns, Bytes(column)),
            Axis(select(swap, self.outputs, self.inputs), Bytes(channel)),
            width=Bytes(select(swap, self.inputs, self.outputs)),
            when=base != 0,
            requires=side * side * column * select(input_outer, cin, 1) < limit,
        )


@dataclass(frozen=True, kw_only=True)
class PoolWindow:
    """Square pool with a common field width for stride, size and padding."""

    stride: Formula
    size: Formula
    left: Formula
    top: Formula
    field_bits: int

    def limits(
        self,
        *,
        rows: Formula,
        columns: Formula,
        image: tuple[Formula, Formula],
        counters: tuple[Formula, ...],
        counter_bits: int,
    ) -> tuple[Formula, ...]:
        if any(type(n) is not int or n < 1 for n in (self.field_bits, counter_bits)):
            raise ValueError("expected positive field and counter widths")
        maximum = (1 << self.field_bits) - 1
        height, width = image
        return (
            self.stride > 0,
            self.stride <= maximum,
            self.size > 0,
            self.size <= maximum,
            self.left <= maximum,
            self.top <= maximum,
            columns <= width,
            rows <= height,
            *(n < 1 << counter_bits for n in counters),
        )
