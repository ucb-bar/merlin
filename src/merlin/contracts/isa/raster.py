"""Row-major traversal for tiled images and channels-last filters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..formulas import (
    Formula,
    Symbols,
    all_of,
    any_of,
    ceil_div,
    maximum,
    minimum,
    negate,
)
from ..views import Record
from .effects import footprint
from .equations import (
    Address,
    Axis,
    BeatAxis,
    Bytes,
    Equations,
    LoopInputs,
    PairedRows,
    Rows,
    Transfer,
    Window,
    walk,
)
from .matrix import TileDMA
from .sequence import Stage
from .spatial import FilterTile, SpatialTile, WindowAxis
from .traversal import ProductStages

if TYPE_CHECKING:
    from .host_interface import InterleavedStore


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

    def fits_rows(self, capacity: Formula) -> Formula:
        """A dense accumulator row starts on a pixel group boundary, except for a single row."""
        t = self.tile
        rows = t.batches * t.rows * ceil_div(t.channels, self.channels)
        return all_of(any_of(rows == 1, self.tail == 0), rows * t.columns <= capacity)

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


@dataclass(frozen=True)
class RasterWindow:
    """Clipped image extent and the two equations defining it."""

    shape: tuple[Formula, Formula]
    equations: Equations


@dataclass(frozen=True)
class RasterProduct:
    """A filter shared across a pixel raster. Null pointers disable individual ports.

    The DMA reads a contiguous NHWC window, an HWIO or depthwise filter and a bias
    vector. Arbitrary layouts require a different projection. Transfer validity is
    independent of the positive shape guard used for command counts.
    """

    raster: Raster
    filters: FilterSweep
    activation: Formula
    weights: Formula
    bias: Formula
    output: Formula
    address_limit: Formula
    offset_limit: Formula

    def __post_init__(self) -> None:
        names = {str(p) for p in (self.activation, self.weights, self.bias, self.output)}
        if len(names) != 4 or not all(name.isidentifier() for name in names):
            raise ValueError("expected distinct raster port names")
        if str(self.raster.tile.channels) != str(self.filters.tile.outputs):
            raise ValueError("filter outputs must match the raster channels")
        if not all(isinstance(limit, Formula) for limit in (self.address_limit, self.offset_limit)):
            raise TypeError("expected symbolic address and offset limits")

    @property
    def nonempty(self) -> Formula:
        return all_of(*(n > 0 for n in self.axes))

    @property
    def axes(self) -> tuple[Formula, ...]:
        """NHWC output coordinates followed by the filter's three reduction axes."""
        t, f = self.raster.tile, self.filters.tile
        return t.batches, t.rows, t.columns, t.channels, f.rows, f.columns, f.inputs

    def inputs(
        self, *, tile: tuple[Formula, Formula, Formula, Formula], reduction: tuple[Formula, Formula, Formula],
        activation: Formula, weights: Formula, bias: Formula, output: Formula,
        strides: Mapping[str, Formula], **geometry: Formula,
    ) -> LoopInputs:
        """Bind setup fields to the axes and addresses already named by this sweep."""
        axes = tuple(map(str, self.axes))
        if len(tile) != 4 or len(reduction) != 3 or len(set(axes)) != 7 or geometry.keys() & set(axes):
            raise ValueError("expected four output and three distinct reduction axes")
        shape = dict(zip(axes, (*tile, *reduction), strict=True))
        ports = self.activation, self.weights, self.bias, self.output
        addresses = dict(zip(map(str, ports), (activation, weights, bias, output), strict=True))
        return LoopInputs(shape={**geometry, **shape}, addresses=addresses, strides=strides)

    def stationary(
        self,
        stages: ProductStages,
        *,
        taps: tuple[Formula, Formula],
        load: tuple[str, Formula, Formula, Formula],
        seed: tuple[str, Formula, Formula],
        groups: Formula,
        products: Formula,
        remainder: Formula,
        store: str,
        configure: str,
    ) -> tuple[Equations, Equations]:
        """Hold one group over the raster. Derive both the group projections and command counts."""
        read, step, limit, fetches = load
        bias, batch, width = seed
        taps_name, taps_per_group = taps
        channels = self.raster.tile.channels
        eq = Equations(
            {str(taps_name): maximum(taps_per_group, 1)},
            {str(batch): minimum(channels, width)},
            {str(step): minimum(channels, limit)},
            {str(fetches): self.filters.groups(step)},
            {str(groups): self.filters.groups(self.raster.channels, taps=taps_name)},
            {str(products): self.raster.visits(groups)},
            {str(remainder): self.raster.tail},
        )
        counts = Equations(
            {read: (self.weights != 0) * fetches},
            {bias: self.raster.visits(self.bias != 0, channels=batch)},
            stages.counted(products, groups),
            {store: self.raster.visits(self.output != 0, channels=self.raster.channels)},
            {configure: (self.bias != 0) + (self.activation != 0) + (self.weights != 0)},
        )
        return eq, counts

    def window(
        self, *, stride: Formula, dilation: Formula,
        vertical: tuple[Formula, Formula], horizontal: tuple[Formula, Formula],
    ) -> RasterWindow:
        """Use the same projected span for transfer geometry and the address bound."""
        h = Formula.symbol(f"{self.activation}_rows")
        w = Formula.symbol(f"{self.activation}_columns")
        spans = self.spans(h, w, stride, dilation, vertical=vertical, horizontal=horizontal)
        return RasterWindow((h, w), spans)

    def spans(
        self,
        height: Formula,
        width: Formula,
        stride: Formula,
        dilation: Formula,
        *,
        vertical: tuple[Formula, Formula],
        horizontal: tuple[Formula, Formula],
    ) -> Equations:
        t, f = self.raster.tile, self.filters.tile
        rows = WindowAxis(t.rows, f.rows, *vertical)
        cols = WindowAxis(t.columns, f.columns, *horizontal)
        return Equations(
            {str(height): clipped_span(rows, stride, dilation)},
            {str(width): clipped_span(cols, stride, dilation)},
        )

    @property
    def configured(self) -> Formula:
        return any_of(self.bias != 0, self.activation != 0, self.weights != 0)

    def read(
        self,
        shape: tuple[Formula, Formula],
        inner: tuple[Formula, Formula, Formula],
        *,
        contiguous: Formula,
        depthwise: Formula,
        outputs: Formula,
        bias_bytes: Bytes,
        use_bias: Formula,
    ) -> Record:
        t, f = self.raster.tile, self.filters.tile
        h, w = shape
        image = Window((t.batches, h, w, f.inputs), inner, self.filters.element)
        valid = all_of(contiguous, h > 0, w > 0, f.inputs > 0, image.last.value < self.offset_limit)
        dense = self.filters.dense(str(self.weights), self.weights)
        diagonal = self.filters.depthwise(f"{self.weights} depthwise", self.weights, outputs=outputs)
        return footprint(
            image.transfer(str(self.activation), Address(self.activation)).when(
                self.activation != 0, requires=valid
            ),
            dense.when(all_of(self.weights != 0, negate(depthwise))),
            diagonal.when(all_of(self.weights != 0, depthwise)),
            walk(
                str(self.bias),
                self.bias,
                width=Bytes(t.channels * bias_bytes.value),
                when=all_of(self.bias != 0, use_bias),
            ),
            requires=all_of(
                t.batches > 0,
                t.channels > 0,
                self.activation < self.address_limit,
                self.weights < self.address_limit,
                self.bias < self.address_limit,
            ),
        )

    def write(self, port: PairedRows, *extras: Record, remainder: Formula, requires: Formula) -> Record:
        t = self.raster.tile
        return footprint(
            *self.raster.paired(
                str(self.output), self.output, port, tail=f"{self.output} last pixel block", remainder=remainder
            ),
            *extras,
            when=self.output != 0,
            requires=all_of(
                t.batches > 0,
                t.channels > 0,
                t.rows > 0,
                t.columns > 0,
                self.output < self.address_limit,
                requires,
                self.raster.last.value < self.offset_limit,
            ),
        )


@dataclass(frozen=True)
class ChannelsLast(RasterProduct):
    """NHWC activations and results, HWIO filters, and a bias per output channel.

    All intermediate names belong to the traversal. Register fields enter only
    through bind(), in tensor order. Pixel and channel group sizes are independent.
    """

    pitches: tuple[Formula, Formula, Formula]

    @classmethod
    def square(cls, dma: TileDMA, *, pitches: tuple[Formula, Formula, Formula]) -> ChannelsLast:
        """Both operands and the output share the array width and address generator."""
        v = Symbols()
        return cls.tiled(
            pitches=pitches, pixels=v.DIM, channels=v.DIM, element=Bytes(dma.element),
            address_limit=dma.loop_end, offset_limit=dma.offset_limit,
        )

    @classmethod
    def tiled(
        cls, *, pixels: Formula, channels: Formula | tuple[Formula, Formula], element: Bytes,
        pitches: tuple[Formula, Formula, Formula],
        address_limit: Formula, offset_limit: Formula,
    ) -> ChannelsLast:
        """Pitches for input, filter and result are counted in bytes."""
        if len(set(map(str, pitches))) != 3 or not all(str(p).isidentifier() for p in pitches):
            raise ValueError("expected three named pitch ports")
        # A square array has the same input and output channel grouping.
        depth, columns = channels if isinstance(channels, tuple) else (channels, channels)
        _, weights, output = pitches
        v = Symbols()
        raster = Raster(SpatialTile(v.batches, v.orows, v.ocols, v.pochs), (v.out_rows, v.out_cols),
                        Bytes(output), pixels=pixels, channels=columns)
        filters = FilterSweep(FilterTile(v.krows, v.kcols, v.kchs, v.pochs),
                              (v.kernel_dim, v.in_channels, weights), element, lanes=depth)
        return cls(raster, filters, v.input, v.weights, v.bias, v.output, address_limit, offset_limit, pitches)

    def bind(
        self, *, image: tuple[Formula, Formula, Formula, Formula], result: tuple[Formula, Formula, Formula],
        tile: tuple[Formula, Formula, Formula, Formula], reduction: tuple[Formula, Formula, Formula],
        kernel: Formula, stride: Formula, padding: Formula, pitches: tuple[Formula, Formula, Formula],
        bias_activation: tuple[Formula, Formula], filter_output: tuple[Formula, Formula],
    ) -> LoopInputs:
        bias, activation = bias_activation
        weights, output = filter_output
        n, h, w, c = image
        rows, cols, outputs = result
        return self.inputs(
            batch_size=n, in_rows=h, in_cols=w, in_channels=c,
            out_rows=rows, out_cols=cols, out_channels=outputs,
            kernel_dim=kernel, stride=stride, padding=padding, tile=tile, reduction=reduction,
            activation=activation, weights=weights, bias=bias, output=output,
            strides=dict(zip(map(str, self.pitches), pitches, strict=True)),
        )

    def filter_stationary(
        self, stages: ProductStages, *, taps: Formula, dilation: Formula,
        vertical: tuple[Formula, Formula], horizontal: tuple[Formula, Formula],
        commands: tuple[str, ...], contiguous: Formula, depthwise: Formula, use_bias: Formula,
        output: InterleavedStore,
    ) -> Stage:
        """Hold each filter group across the raster. Fetch and issue use the same burst widths."""
        v = Symbols()
        name, seed, store, configure = commands
        columns, width = v.block_len * v.DIM, v.block_len_acc * v.DIM
        window = self.window(stride=v.stride, dilation=dilation, vertical=vertical, horizontal=horizontal)
        visits, counts = self.stationary(
            stages, taps=(v.pixels_per_row_eff, taps),
            load=(name, v.weight_och_step, columns, v.weight_loads), seed=(seed, v.bias_och_step, width),
            groups=v.new_weights, products=v.matmuls, remainder=v.last_pixels, store=store, configure=configure,
        )
        reads = self.read(
            window.shape, (v.in_rows, v.in_cols, self.pitches[0]), contiguous=contiguous,
            depthwise=depthwise, outputs=columns, bias_bytes=Bytes(v.acc_bytes), use_bias=use_bias,
        )
        writes = self.write(
            output.rows.port(v.paired, v.apart), output.sideband.write(output.emit),
            remainder=v.last_pixels, requires=output.requires,
        )
        return Stage(equations=Equations(output.direct, window.equations, output.dma.bursts, visits),
                     counts=counts, reads=reads, writes=writes)
