"""Row-major traversal for tiled images and channels-last filters."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula, ceil_div, minimum
from ..views import Record
from .equations import (
    Address,
    Axis,
    BeatAxis,
    Bytes,
    PairedRows,
    Rows,
    Transfer,
    Window,
)
from .spatial import FilterTile, SpatialTile, WindowAxis


def clipped_span(axis: WindowAxis, stride: Formula, dilation: Formula) -> Formula:
    """Fetch a complete stride per output and insert the gaps between dilated taps."""
    taps = axis.taps
    return axis.outputs * stride + taps + (dilation - 1) * (taps - 1) - 1 - axis.before - axis.after


@dataclass(frozen=True)
class Raster:
    """Walk NHWC in blocks of pixels and contiguous bytes. Pitches are in bytes."""

    tile: SpatialTile
    image: tuple[Formula, Formula]
    pitch: Bytes
    pixels: Formula
    channels: Formula

    def __post_init__(self) -> None:
        if not isinstance(self.pitch, Bytes):
            raise TypeError("a raster needs a byte pitch")
        if len(self.image) != 2:
            raise ValueError("expected image height and width")
        if not all(isinstance(n, Formula) for n in (*self.image, self.pixels, self.channels)):
            raise TypeError("expected symbolic image and grouping dimensions")

    def visits(self, groups: Formula, *, channels: Formula | None = None) -> Formula:
        """Repeat each group over pixel blocks, optionally stepping through channels."""
        t = self.tile
        count = groups * t.batches * t.rows * ceil_div(t.columns, self.pixels)
        return count if channels is None else count * ceil_div(t.channels, channels)

    @property
    def tail(self) -> Formula:
        return self.tile.columns % self.pixels

    @property
    def last(self) -> Bytes:
        """Offset of the last block start, for the address generator counter."""
        t, (height, width) = self.tile, self.image
        pixel = (
            (t.batches - 1) * height * width + (t.rows - 1) * width + (t.columns - 1) // self.pixels * self.pixels
        )
        channel = (t.channels - 1) // self.channels * self.channels
        return Bytes(pixel * self.pitch.value + channel)

    def paired(
        self,
        name: str,
        base: Formula,
        port: PairedRows,
        *,
        tail: str,
        remainder: Formula,
    ) -> tuple[Record, ...]:
        """Split the final block and send second beats only for complete channel groups."""
        t, (height, width) = self.tile, self.image
        c, p, stride = self.channels, self.pixels, self.pitch.value
        return port.blocks(
            name,
            base,
            rows=p,
            tail=tail,
            tail_rows=remainder,
            outer=(
                Axis(t.batches, Bytes(height * width * stride)),
                Axis(t.rows, Bytes(width * stride)),
            ),
            block=Axis(t.columns // p, Bytes(p * stride)),
            inner=(BeatAxis(ceil_div(t.channels, c), Bytes(c), complete=t.channels // c),),
            tail_base=base + t.columns // p * p * stride,
        )


@dataclass(frozen=True)
class FilterSweep:
    """An HWIO filter tile with independent input and output channel grouping."""

    tile: FilterTile
    inner: tuple[Formula, Formula, Formula]
    element: Bytes
    lanes: Formula

    def __post_init__(self) -> None:
        if not isinstance(self.lanes, Formula):
            raise TypeError("expected a symbolic lane count")
        if len(self.inner) != 3:
            raise ValueError("expected physical filter width, input channels and output pitch")
        if not isinstance(self.element, Bytes):
            raise TypeError("filter element width must be in bytes")

    def groups(self, outputs: Formula, *, taps: Formula | None = None) -> Formula:
        t = self.tile
        columns = t.columns if taps is None else ceil_div(t.columns, taps)
        return ceil_div(t.outputs, outputs) * t.rows * columns * ceil_div(t.inputs, self.lanes)

    def dense(self, name: str, base: Formula) -> Transfer:
        t = self.tile
        return Window((t.rows, t.columns, t.inputs, t.outputs), self.inner, self.element).transfer(
            name, Address(base)
        )

    def depthwise(self, name: str, base: Formula, *, outputs: Formula) -> Transfer:
        """Contiguous per-tap vectors, clipped to a single group in both channel directions."""
        t, e = self.tile, self.element
        return Transfer(
            name,
            Address(base),
            Bytes(minimum(t.outputs, outputs) * e.value),
            Rows(minimum(self.lanes, t.inputs)),
            e,
            repeat=(
                (Rows(t.rows), Bytes(self.inner[0] * e.value)),
                (Rows(t.columns), e),
            ),
        )
