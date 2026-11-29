# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/schedule/convolution/input_rows.py
"""Source-bound resident convolution input-row placement."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from math import prod
from typing import TYPE_CHECKING

from merlin.compiler.schedule.blocks import Geometry

if TYPE_CHECKING:
    from merlin.compiler.target.systolic.convolution.windows import Window2D

# ---- convolution_input_rows --------------------------------------------------------------------


@dataclass(frozen=True)
class ConvolutionResidentInputRows:
    """Injective logical NHWC row cache into caller-owned tiled operand rows.

    A source word x*CI+c maps to row (c//tile)*row_pitch+left+x and
    lane c%tile within its ring slot. Unused row-pitch holes are never read.
    Explicit padded bindings stage the original integer-zero halo. Rolling-window
    ownership proves the original row version; this map supplies no transfer,
    instruction or completion authority. Horizontal stride1 keeps each compute
    input row contiguous. Other strides require an explicit compute_row_step
    binding; the target must independently implement this source-cell sampling.
    Optional stage_channels bounds actual transfer width without changing the
    source CI stride or physical channel-block map; no target limit is inferred.
    Explicit image_windows partition the same private footprint into complete
    original image-row ranges. The original image coordinate selects a window;
    source lifetimes and target transfer/overlap permissions remain separate.
    """

    window: Window2D
    source_identity: str
    channel_tile: int
    base: int
    row_pitch: int
    slots: int
    private_first: int
    private_rows: int
    stage_rows: int
    halo_value: int | None = None
    stage_channels: int | None = None
    compute_row_step: int | None = None
    image_windows: int = 1
    channel_segments: tuple[tuple[int, int, int], ...] | None = None
    _source_sha256: str = field(init=False, repr=False)

    def __post_init__(self):
        self._validate()
        object.__setattr__(self, "_source_sha256", hashlib.sha256(repr(self).encode()).hexdigest())

    def _validate(self):
        from merlin.compiler.target.systolic.convolution.windows import Window2D

        if type(self.window) is not Window2D:
            raise ValueError("resident input rows require the exact original window")
        self.window.__post_init__()
        if (
            type(self.slots) is not int
            or type(self.image_windows) is not int
            or not 0 < self.image_windows < 1 << 63
            or self.slots % self.image_windows
        ):
            raise ValueError("resident image windows need distinct equal private row ranges")
        if (
            type(self.source_identity) is not str
            or len(self.source_identity) != 64
            or any(c not in "0123456789abcdef" for c in self.source_identity)
        ):
            raise ValueError("resident input rows require source-bound windows")
        if (
            self.compute_row_step is None
            and self.window.stride[1] != 1
            or self.compute_row_step is not None
            and (type(self.compute_row_step) is not int or self.compute_row_step != self.window.stride[1])
        ):
            raise ValueError("resident horizontal stride requires an exact explicit compute row-step binding")
        # CountedConvolutionPlan defines the original signed-integer padding
        # as zero. A different affine quantized zero point is not that source.
        if (
            any(self.window.padding)
            and (type(self.halo_value) is not int or self.halo_value != 0)
            or self.halo_value is not None
            and (type(self.halo_value) is not int or self.halo_value != 0)
        ):
            raise ValueError("padded resident rows require explicit original integer-zero halo value")
        if (
            any(type(v) is not int or v < 0 for v in (self.base, self.private_first))
            or any(
                type(v) is not int or not 0 < v < 1 << 63
                for v in (self.channel_tile, self.row_pitch, self.slots, self.private_rows, self.stage_rows)
            )
            or self.row_pitch < self.padded_width
            or self.stage_rows > self.row_pitch
            or self.slots // self.image_windows < (self.window.kernel[0] - 1) * self.window.dilation[0] + 1
            or self.base < self.private_first
            or self.end > self.private_first + self.private_rows
            or self.end * self.channel_tile >= 1 << 63
        ):
            raise ValueError("resident input row layout exceeds its explicit private footprint or transport bounds")
        if self.stage_channels is not None and (
            type(self.stage_channels) is not int
            or not 0 < self.stage_channels < 1 << 63
            or self.stage_channels % self.channel_tile
        ):
            raise ValueError("resident channel staging requires an explicit positive whole-channel-block limit")
        if self.channel_segments is not None:
            ci = self.window.input_shape[-1]
            if (
                type(self.channel_segments) is not tuple
                or not self.channel_segments
                or any(
                    type(s) is not tuple or len(s) != 3 or any(type(v) is not int for v in s)
                    for s in self.channel_segments
                )
            ):
                raise ValueError("input channel segments require exact static original channel intervals and row bases")
            first = 0
            for channel, count, base in self.channel_segments:
                if (
                    channel != first
                    or count <= 0
                    or channel % self.channel_tile
                    or channel + count > ci
                    or channel + count < ci
                    and count % self.channel_tile
                    or channel
                    and channel % (self.stage_channels or ci)
                    or base < self.private_first
                ):
                    raise ValueError("input channel segments change original channel coverage or transfer boundaries")
                first += count
            windows = self.physical_windows
            if (
                first != ci
                or self.channel_segments[0][2] != self.base
                or any(a < d and c < b for i, (a, b) in enumerate(windows) for c, d in windows[i + 1 :])
            ):
                raise ValueError("input channel segments require complete original coverage and disjoint physical rows")
        if self.image_windows > 1 and self.slots // self.image_windows < (
            (self.window.kernel[0] - 1) * self.window.dilation[0]
            + 1
            + (self.window.output_spatial[0] - 1) * self.window.stride[0]
        ):
            raise ValueError("resident image windows must each own their complete original source rows")

    @property
    def padded_width(self):
        return self.window.input_shape[2] + self.window.padding[1] + self.window.padding[3]

    @property
    def row_step(self):
        """Physical rows between consecutive output samples, not a target encoding."""
        return 1 if self.compute_row_step is None else self.compute_row_step

    @property
    def channel_blocks(self):
        return (self.window.input_shape[-1] + self.channel_tile - 1) // self.channel_tile

    @property
    def rows_per_source_row(self):
        return self.row_pitch * self.channel_blocks

    @property
    def physical_windows(self):
        """Actual disjoint row intervals; holes between segments are unowned."""
        if self.channel_segments is None:
            return ((self.base, self.base + self.slots * self.rows_per_source_row),)
        if (
            type(self.channel_segments) is not tuple
            or not self.channel_segments
            or any(
                type(s) is not tuple or len(s) != 3 or any(type(v) is not int for v in s) for s in self.channel_segments
            )
        ):
            raise ValueError("input channel segments require typed static interval triples")
        return tuple(
            (base, base + self.slots * ((count + self.channel_tile - 1) // self.channel_tile) * self.row_pitch)
            for channel, count, base in self.channel_segments
        )

    @property
    def end(self):
        return max(stop for first, stop in self.physical_windows)

    @property
    def allocated_rows(self):
        return sum(stop - first for first, stop in self.physical_windows)

    def disjoint_from(self, first, count):
        return all(stop <= first or base >= first + count for base, stop in self.physical_windows)

    def _emit_slot_channel(self, builder, slot, channel, column):
        if self.channel_segments is None:
            return builder.op(
                "add",
                self.base,
                builder.op(
                    "add",
                    builder.op("mul", slot, self.rows_per_source_row),
                    builder.op(
                        "add", builder.op("mul", builder.op("udiv", channel, self.channel_tile), self.row_pitch), column
                    ),
                ),
            )
        if len(self.channel_segments) > 1 and not callable(getattr(builder, "select", None)):
            raise ValueError("segmented input row map requires the original typed index select builder")

        def segment(channel_first, count, base):
            blocks = (count + self.channel_tile - 1) // self.channel_tile
            within = builder.op("udiv", builder.op("sub", channel, channel_first), self.channel_tile)
            return builder.op(
                "add",
                base,
                builder.op(
                    "add",
                    builder.op("mul", slot, blocks * self.row_pitch),
                    builder.op("add", builder.op("mul", within, self.row_pitch), column),
                ),
            )

        result = segment(*self.channel_segments[-1])
        for item in reversed(self.channel_segments[:-1]):
            result = builder.select(builder.cmp("ult", channel, item[0] + item[1]), segment(*item), result)
        return result

    @property
    def initial_load_commands(self):
        rows = (self.window.kernel[0] - 1) * self.window.dilation[0] + 1
        if self.image_windows > 1:
            rows += (self.window.output_spatial[0] - 1) * self.window.stride[0]
        return self.stage_command_bound(rows)

    def stage_command_bound(self, source_rows):
        """Bound emitted row/halo/channel transfers, independently of queue slots."""
        if type(source_rows) is not int or not 0 < source_rows <= self.slots:
            raise ValueError("resident staging bound needs actual private source rows")
        _, left, _, right = self.window.padding

        def chunks(count):
            return (count + self.stage_rows - 1) // self.stage_rows

        per_row = max(chunks(left) + chunks(self.window.input_shape[2]) + chunks(right), chunks(self.padded_width))
        ci = self.window.input_shape[-1]
        channel_chunks = 1 if self.stage_channels is None else (ci + self.stage_channels - 1) // self.stage_channels
        return per_row * source_rows * channel_chunks

    def revalidate(self):
        self._validate()
        if hashlib.sha256(repr(self).encode()).hexdigest() != self._source_sha256:
            raise ValueError("original resident input layout changed")

    def rolling_plan(self):
        from merlin.compiler.target.common.pipeline.program_limits import AddressWindow
        from merlin.compiler.target.systolic.spatial.rolling_window import RollingWindowPlan

        self.revalidate()
        oh, ow = self.window.output_spatial
        pitch = self.rows_per_source_row * self.channel_tile
        return RollingWindowPlan(
            self.window,
            self.source_identity,
            0,
            ow,
            0,
            oh,
            AddressWindow("logical_resident_input", 0, self.slots * pitch),
            self.slots,
            pitch,
            image_windows=self.image_windows,
        )

    def physical_cell(self, cache_byte):
        """Exact static map used by independent cell/layout checks."""
        self.revalidate()
        pitch = self.rows_per_source_row * self.channel_tile
        ci = self.window.input_shape[-1]
        if type(cache_byte) is not int or not 0 <= cache_byte < self.slots * pitch:
            raise ValueError("resident input cache byte outside original footprint")
        slot, within = divmod(cache_byte, pitch)
        if within >= self.window.input_shape[2] * ci:
            raise ValueError("resident input padding hole has no source word")
        x, c = divmod(within, ci)
        if self.channel_segments is None:
            address = self.base + slot * self.rows_per_source_row + (c // self.channel_tile) * self.row_pitch
        else:
            first, count, base = next(s for s in self.channel_segments if s[0] <= c < s[0] + s[1])
            address = (
                base
                + slot * ((count + self.channel_tile - 1) // self.channel_tile) * self.row_pitch
                + ((c - first) // self.channel_tile) * self.row_pitch
            )
        return address + self.window.padding[1] + x, c % self.channel_tile

    def emit_row(self, builder, output_row, ky, kx, channel):
        oh, ow = self.window.output_spatial
        y = builder.op("urem", builder.op("udiv", output_row, ow), oh)
        x = builder.op("urem", output_row, ow)
        image = None if self.image_windows == 1 else builder.op("udiv", output_row, oh * ow)
        return self.emit_row_coordinates(builder, y, x, ky, kx, channel, image=image)

    def emit_row_coordinates(self, builder, output_y, output_x, ky, kx, channel, *, image=None):
        """Map original coordinates directly, without decoding a logical byte.

        The checked source consumer owns the output/tap domain and matching
        consume/complete boundary. Coordinates may be hoisted out of reduction
        and output-channel loops. Padded rows use the existing staged zero halo;
        this neither changes source samples nor grants early slot reuse.
        """
        self.revalidate()
        windows = getattr(self, "image_windows", 1)
        if windows > 1 and image is None:
            raise ValueError("resident image windows require their original source image")
        # Physical columns already contain the original left halo, cancelling
        # the source's -left. Ring slots use unbiased y even for zero halo rows.
        slot = builder.op(
            "urem",
            builder.op(
                "add",
                builder.op("mul", output_y, self.window.stride[0]),
                builder.op("mul", ky, self.window.dilation[0]),
            ),
            self.slots // windows,
        )
        if windows > 1:
            slot = builder.op("add", slot, builder.op("mul", builder.op("urem", image, windows), self.slots // windows))
        sample_x = output_x if self.window.stride[1] == 1 else builder.op("mul", output_x, self.window.stride[1])
        column = builder.op("add", sample_x, builder.op("mul", kx, self.window.dilation[1]))
        return self._emit_slot_channel(builder, slot, channel, column)

    def emit_stage(self, builder, fields, lower, *, channel_interval=None):
        """Bind an original stage row through its exact tiled cell map.

        A pending input owner may issue one original channel transfer at its
        first reader. Its static interval must equal one complete transfer of
        this row's existing stage_channels partition, including its real tail.
        Default emission retains every original channel transfer in order.
        """
        self.revalidate()
        width, ci = self.window.input_shape[2:]
        if channel_interval is not None:
            part = self.stage_channels or ci
            if (
                type(channel_interval) is not tuple
                or len(channel_interval) != 2
                or any(type(v) is not int for v in channel_interval)
                or not 0 <= channel_interval[0] < ci
                or channel_interval[0] % part
                or channel_interval[1] != min(part, ci - channel_interval[0])
            ):
                raise ValueError("input stage interval changes its original channel transfer partition")
        slot = builder.op("udiv", fields["cache_byte"], self.rows_per_source_row * self.channel_tile)
        local = builder.op("add", self.base, builder.op("mul", slot, self.rows_per_source_row))
        if channel_interval is not None or self.stage_channels is not None and self.stage_channels < ci:
            original_lower = lower

            def split_channels(kind, args):
                def part(channel, depth):
                    address = (
                        builder.op(
                            "add",
                            args["local_row"],
                            builder.op("mul", builder.op("udiv", channel, self.channel_tile), self.row_pitch),
                        )
                        if self.channel_segments is None
                        else self._emit_slot_channel(
                            builder, slot, channel, builder.op("sub", args["local_row"], local)
                        )
                    )
                    value = dict(args, columns=depth, local_row=address)
                    if kind == "stage_input_rows":
                        value["first_element"] = builder.op("add", args["first_element"], channel)
                    original_lower(kind, value)

                if channel_interval is not None:
                    part(*channel_interval)
                else:
                    whole, tail = divmod(ci, self.stage_channels)
                    builder.loop(
                        0,
                        whole,
                        1,
                        lambda index: part(builder.op("mul", index, self.stage_channels), self.stage_channels),
                    )
                    if tail:
                        part(whole * self.stage_channels, tail)

            lower = split_channels
        if not any(self.window.padding):

            def part(x, count):
                lower(
                    "stage_input_rows",
                    dict(
                        first_element=builder.op("add", fields["source_byte"], builder.op("mul", x, ci)),
                        local_row=builder.op("add", local, x),
                        rows=count,
                        columns=ci,
                        row_stride_elements=ci,
                        block_stride_rows=self.row_pitch,
                    ),
                )

            def valid():
                whole, tail = divmod(width, self.stage_rows)
                builder.loop(
                    0, whole, 1, lambda index: part(builder.op("mul", index, self.stage_rows), self.stage_rows)
                )
                if tail:
                    part(whole * self.stage_rows, tail)

            builder.branch(fields["valid"], valid, lambda: None)
            return
        left, right = self.window.padding[1], self.window.padding[3]

        def pieces(count, emit):
            whole, tail = divmod(count, self.stage_rows)
            if whole:
                builder.loop(
                    0, whole, 1, lambda index: emit(builder.op("mul", index, self.stage_rows), self.stage_rows)
                )
            if tail:
                emit(whole * self.stage_rows, tail)

        def fill(first, count):
            if not count:
                return

            def part(x, rows):
                lower(
                    "fill_input_rows",
                    dict(
                        value=self.halo_value,
                        local_row=builder.op("add", local, builder.op("add", first, x)),
                        rows=rows,
                        columns=ci,
                        block_stride_rows=self.row_pitch,
                    ),
                )

            pieces(count, part)

        def valid():
            fill(0, left)

            def part(x, count):
                lower(
                    "stage_input_rows",
                    dict(
                        first_element=builder.op("add", fields["source_byte"], builder.op("mul", x, ci)),
                        local_row=builder.op("add", local, builder.op("add", left, x)),
                        rows=count,
                        columns=ci,
                        row_stride_elements=ci,
                        block_stride_rows=self.row_pitch,
                    ),
                )

            pieces(width, part)
            fill(left + width, right)

        if any(self.window.padding):
            builder.branch(fields["valid"], valid, lambda: fill(0, self.padded_width))
        else:
            builder.branch(fields["valid"], valid, lambda: None)

    def record(self):
        self.revalidate()
        return dict(
            schema="merlin.convolution_resident_input_rows.v1",
            source_sha256=self._source_sha256,
            layout=asdict(self),
            private_row_interval=[min(first for first, stop in self.physical_windows), self.end],
            private_row_windows=self.physical_windows,
            allocated_rows=self.allocated_rows,
            compute_read_row_step=self.row_step,
            mapping=(
                (
                    "segment_base+slot*segment_channel_blocks*row_pitch+((channel-segment_first)//tile)*row_pitch+left+x; lane=channel%tile; "
                    if self.channel_segments is not None
                    else "slot*rows_per_source_row + (channel//tile)*row_pitch + left+x; lane=channel%tile; "
                )
                + "halo uses original padded coordinates and explicit original integer-zero fill"
                + (
                    "; slot=(image%image_windows)*(slots/image_windows)+unbiased_y%(slots/image_windows)"
                    if self.image_windows > 1
                    else ""
                )
                + (
                    "; compute source_x=output_x*stride_x+kx*dilation_x-left; "
                    "sample r reads base_compute_row+r*stride_x"
                    if self.row_step != 1
                    else ""
                )
            ),
            qualification=(
                "exact source-cell and lifetime map; target transfer, row-step and full completion remain separate"
            ),
        )


# Preserve the original public lookup and pickle identities.
for _definition in (ConvolutionResidentInputRows,):
    _definition.__module__ = "merlin.compiler.target.systolic.convolution.windows"
del _definition


# ---- affine_gather_runs ------------------------------------------------------------------------
# Exact constant-stride runs for flattened valid convolution windows.
#
# The plan splits at output-row boundaries. Each fragment therefore has one
# constant input-row stride and one contiguous destination-row interval. It does
# not select a device, command encoding, capacity or profitability policy.


@dataclass(frozen=True)
class ConvolutionGatherRuns:
    input_shape: tuple[int, int, int, int]
    output_spatial: tuple[int, int, int]
    stride: tuple[int, int]
    dilation: tuple[int, int]
    kernel: tuple[int, int]
    max_rows: int

    def __post_init__(self):
        for values, rank in (
            (self.input_shape, 4),
            (self.output_spatial, 3),
            (self.stride, 2),
            (self.dilation, 2),
            (self.kernel, 2),
        ):
            if (
                type(values) is not tuple
                or len(values) != rank
                or any(type(v) is not int or not 0 < v < 1 << 63 for v in values)
            ):
                raise ValueError("positive exact affine gather extents required")
        if type(self.max_rows) is not int or not 0 < self.max_rows < 1 << 63:
            raise ValueError("positive selected row capacity required")
        b, h, w, _ = self.input_shape
        kh, kw = self.kernel
        sh, sw = self.stride
        dh, dw = self.dilation
        expected = (b, (h - dh * (kh - 1) - 1) // sh + 1, (w - dw * (kw - 1) - 1) // sw + 1)
        if self.output_spatial != expected or prod(self.input_shape) >= 1 << 63:
            raise ValueError("affine gather requires the complete exact valid window and signed index bounds")
        ci = self.input_shape[3]
        if max(sw * ci, dh * w * ci, dw * ci) >= 1 << 63:
            raise ValueError("affine gather byte pitches exceed signed index bounds")

    @property
    def source_row_stride(self):
        return self.stride[1] * self.input_shape[3]

    def max_fragments(self, count):
        if type(count) is not int or not 0 < count <= self.max_rows:
            raise ValueError("gather row count exceeds its selected capacity")
        width = self.output_spatial[2]
        return min(count, 1 + (count + width - 2) // width)

    def fragments(self, first, count):
        """Exact static reference, including image, spatial and row tails."""
        self.max_fragments(count)
        if type(first) is not int or first < 0 or first + count > prod(self.output_spatial):
            raise ValueError("gather fragment exceeds the complete output spatial extent")
        _, h, w, ci = self.input_shape
        _, oh, ow = self.output_spatial
        sh, sw = self.stride
        result, used = [], 0
        while used < count:
            position = first + used
            image, spatial = divmod(position, oh * ow)
            y, x = divmod(spatial, ow)
            length = min(count - used, ow - x)
            offset = ((image * h + y * sh) * w + x * sw) * ci
            result.append((offset, used, length))
            used += length
        return tuple(result)


def emit_convolution_gather_runs(plan, builder, first, count, *, max_count=None):
    """Emit target-neutral integer index SSA using supplied arithmetic builders.

    Builders supply integer ``op``, ``cmp`` and ``select`` only. Zero-length
    inactive fragments may remain when a dynamic start needs fewer than the
    worst-case fragment count; command consumers must guard those lengths.
    Dynamic counts require an explicit static ``max_count`` from the caller's
    checked iteration domain. The caller proves ``0 <= count <= max_count``
    and ``first + count`` within the complete spatial extent; this index emitter
    does not establish those premises or grant a transfer's physical effects.
    """
    if type(plan) is not ConvolutionGatherRuns:
        raise ValueError("exact original affine gather plan required")
    bound = count if max_count is None else max_count
    fragments = plan.max_fragments(bound)
    if type(count) is int and not 0 < count <= bound:
        raise ValueError("gather row count exceeds its explicit bounded domain")
    _, h, w, ci = plan.input_shape
    _, oh, ow = plan.output_spatial
    sh, sw = plan.stride
    result, used = [], 0
    for _ in range(fragments):
        position = builder.op("add", first, used)
        image = builder.op("udiv", position, oh * ow)
        y = builder.op("urem", builder.op("udiv", position, ow), oh)
        x = builder.op("urem", position, ow)
        remaining = builder.op("sub", count, used)
        boundary = builder.op("sub", ow, x)
        length = builder.select(builder.cmp("ult", remaining, boundary), remaining, boundary)
        offset = builder.op(
            "add",
            builder.op("mul", image, h * w * ci),
            builder.op("add", builder.op("mul", y, sh * w * ci), builder.op("mul", x, sw * ci)),
        )
        result.append((offset, used, length))
        used = builder.op("add", used, length)
    return tuple(result)


@dataclass(frozen=True)
class ConvolutionResidentPanel:
    """One complete-reduction RHS panel in a caller-owned private row epoch."""

    tile: int
    channel_tiles: int
    reduction_tiles: int
    column_blocks: int
    rhs_base: int
    rhs_rows: int
    accumulator_rows: int
    operand_capacity_rows: int
    accumulator_capacity_rows: int

    def __post_init__(self):
        if (
            any(
                type(v) is not int or not 0 < v < 1 << 63
                for v in (
                    self.tile,
                    self.channel_tiles,
                    self.reduction_tiles,
                    self.column_blocks,
                    self.rhs_base,
                    self.rhs_rows,
                    self.accumulator_rows,
                    self.operand_capacity_rows,
                    self.accumulator_capacity_rows,
                )
            )
            or self.reduction_tiles % self.channel_tiles
            or self.rhs_rows != self.reduction_tiles * self.column_blocks * self.tile
            or self.accumulator_rows != self.column_blocks * self.tile
            or self.rhs_base < self.tile
            or self.rhs_base % self.tile
            or self.rhs_base + self.rhs_rows > self.operand_capacity_rows
            or self.accumulator_rows > self.accumulator_capacity_rows
        ):
            raise ValueError("resident convolution needs disjoint complete bounded tile windows")

    def rhs_row(self, tap, channel_tile, column_block, *, active_column_blocks=None):
        active = self.column_blocks if active_column_blocks is None else active_column_blocks
        if (
            any(type(v) is not int or v < 0 for v in (tap, channel_tile, column_block))
            or type(active) is not int
            or not 0 < active <= self.column_blocks
            or tap * self.channel_tiles + channel_tile >= self.reduction_tiles
            or channel_tile >= self.channel_tiles
            or column_block >= active
        ):
            raise ValueError("resident convolution tile leaves its original panel")
        return self.rhs_base + ((tap * self.channel_tiles + channel_tile) * active + column_block) * self.tile


def plan_convolution_resident_panel(weight_shape, geometry, *, private_rows_owned=False, max_column_blocks=None):
    """Maximize complete-K column residency within explicit separate stores.

    One activation tile occupies rows [0,tile). RHS tiles have an injective
    reduction-major layout at the opposite end. Accumulator tiles remain live
    together until complete reductions store them. No operand/accumulator spill,
    hardware overlap or measured profitability is inferred.
    """
    if type(geometry) is not Geometry or private_rows_owned is not True:
        raise ValueError("resident convolution requires an explicit private resource epoch")
    if (
        type(weight_shape) is not tuple
        or len(weight_shape) != 4
        or any(type(v) is not int or not 0 < v < 1 << 63 for v in weight_shape)
        or prod(weight_shape) >= 1 << 63
        or any(
            type(v) is not int or not 0 < v < 1 << 63
            for v in (geometry.block, geometry.operand_rows, geometry.accumulator_rows)
        )
        or geometry.separate_accumulator_space is not True
    ):
        raise ValueError("resident convolution requires positive geometry and separate accumulator rows")
    if max_column_blocks is not None and (type(max_column_blocks) is not int or max_column_blocks <= 0):
        raise ValueError("positive explicit resident column bound required")
    kh, kw, ci, co = weight_shape
    tile = geometry.block
    channel_tiles = (ci + tile - 1) // tile
    reduction_tiles = kh * kw * channel_tiles
    blocks = min(
        (co + tile - 1) // tile,
        (geometry.operand_rows - tile) // (reduction_tiles * tile),
        geometry.accumulator_rows // tile,
    )
    if max_column_blocks is not None:
        blocks = min(blocks, max_column_blocks)
    if blocks <= 0:
        return None
    rhs_rows = reduction_tiles * blocks * tile
    rhs_base = ((geometry.operand_rows - rhs_rows) // tile) * tile
    if rhs_base < tile or rhs_base + rhs_rows > geometry.operand_rows or blocks * tile > geometry.accumulator_rows:
        raise ValueError("resident convolution layout exceeds its supplied resources")
    return ConvolutionResidentPanel(
        tile,
        channel_tiles,
        reduction_tiles,
        blocks,
        rhs_base,
        rhs_rows,
        blocks * tile,
        geometry.operand_rows,
        geometry.accumulator_rows,
    )


def emit_convolution_matrix_gather(plan, builder, first, count, *, reduction_block, reduction_tile, max_count=None):
    """Map one checked logical im2col tile to exact original NHWC fragments.

    The logical matrix is (B*OH*OW, KH*KW*CI), in original ky/kx/channel
    order. A reduction tile must divide CI, so it cannot cross a source tap.
    The caller supplies the checked matrix iteration domain and owns original
    dtypes, all arithmetic/readout semantics, nonalias and physical row bounds.
    Each returned tuple is (source element, destination row, row count); issue
    consumers guard zero counts and retain their original completion contract.
    No host payload copy, target command or storage permission is introduced.
    """
    if type(plan) is not ConvolutionGatherRuns:
        raise ValueError("matrix gathers require the exact original valid window")
    plan.__post_init__()
    ci = plan.input_shape[-1]
    if type(reduction_tile) is not int or reduction_tile <= 0 or ci % reduction_tile:
        raise ValueError("matrix gather reduction tile must divide original input channels")
    _, _, width, _ = plan.input_shape
    _, kw = plan.kernel
    dh, dw = plan.dilation
    chunks = ci // reduction_tile
    if type(reduction_block) is int and not 0 <= reduction_block < plan.kernel[0] * kw * chunks:
        raise ValueError("matrix gather reduction block exceeds the original complete K domain")
    tap = builder.op("udiv", reduction_block, chunks)
    ky = builder.op("udiv", tap, kw)
    kx = builder.op("urem", tap, kw)
    channel = builder.op("mul", builder.op("urem", reduction_block, chunks), reduction_tile)
    offset = builder.op(
        "add", builder.op("add", builder.op("mul", ky, dh * width * ci), builder.op("mul", kx, dw * ci)), channel
    )
    return tuple(
        (builder.op("add", base, offset), row, rows)
        for base, row, rows in emit_convolution_gather_runs(plan, builder, first, count, max_count=max_count)
    )
