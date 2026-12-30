"""Verified geometry and affine row runs for convolution windows."""

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Window2D:
    input_shape: tuple[int, int, int, int]
    kernel: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)

    def __post_init__(self):
        for values, count, zero in (
            (self.input_shape, 4, False),
            (self.kernel, 2, False),
            (self.stride, 2, False),
            (self.dilation, 2, False),
            (self.padding, 4, True),
        ):
            if (
                type(values) is not tuple
                or len(values) != count
                or any(type(x) is not int or x < (0 if zero else 1) or x >= 2**63 for x in values)
            ):
                raise ValueError("window transfer requires explicit bounded integer geometry")
        batch, height, width, channels = self.input_shape
        kh, kw = self.kernel
        sh, sw = self.stride
        dh, dw = self.dilation
        top, left, bottom, right = self.padding
        oh = (height + top + bottom - dh * (kh - 1) - 1) // sh + 1
        ow = (width + left + right - dw * (kw - 1) - 1) // sw + 1
        if min(oh, ow) <= 0:
            raise ValueError("window transfer has no output rows")
        if (
            max(
                prod(self.input_shape),
                batch * oh * ow,
                channels * sw,
                oh * sh + dh * (kh - 1) + top,
                ow * sw + dw * (kw - 1) + left,
            )
            >= 2**63
        ):
            raise ValueError("window transfer geometry exceeds signed 64-bit address arithmetic")

    @property
    def output_spatial(self):
        _, height, width, _ = self.input_shape
        kh, kw = self.kernel
        sh, sw = self.stride
        dh, dw = self.dilation
        top, left, bottom, right = self.padding
        return (
            (height + top + bottom - dh * (kh - 1) - 1) // sh + 1,
            (width + left + right - dw * (kw - 1) - 1) // sw + 1,
        )

    @property
    def interior(self):
        """Output coordinates for which every dilated tap lies inside the source."""
        axes = []
        for size, outputs, kernel, stride, dilation, pad in zip(
            self.input_shape[1:3], self.output_spatial, self.kernel, self.stride,
            self.dilation, self.padding[:2], strict=True,
        ):
            # 0 <= out * stride - pad <= size - 1 - dilation * (kernel - 1)
            start = min(outputs, (pad + stride - 1) // stride)
            stop = min(outputs, (size - 1 + pad - dilation * (kernel - 1)) // stride + 1)
            axes.append(range(start, max(start, stop)))
        return tuple(axes)

    def channel_partition(self, tile_k: int) -> dict[str, int]:
        """Count complete and partial channel fragments independently for every tap."""
        if type(tile_k) is not int or tile_k <= 0:
            raise ValueError("expected a positive channel tile")
        taps = prod(self.kernel)
        channels = self.input_shape[-1]
        full, tail = divmod(channels, tile_k)
        # Bounds describe logical geometry only. A real schedule must prove
        # contiguous storage, movement, reduction semantics and completion.
        group = self.kernel[1] if self.dilation[1] == 1 else 1
        grouped = (channels * group + tile_k - 1) // tile_k
        rows, columns = self.interior
        height, width = self.output_spatial
        positions = height * width
        inside = len(rows) * len(columns)
        per_tap = taps * (full + bool(tail))
        per_row = (taps // group) * grouped
        return {
            "taps": taps,
            "mapping_tile_k": tile_k,
            "full_tiles_per_tap": full,
            "tail_channels_per_tap": tail,
            "total_tiles": per_tap,
            "useful_depth": channels * taps,
            "contiguous_padded_nhwc_tiles": per_row,
            "packed_lower_bound": (channels * taps + tile_k - 1) // tile_k,
            "interior_y_start": rows.start,
            "interior_y_stop": rows.stop,
            "interior_x_start": columns.start,
            "interior_x_stop": columns.stop,
            "interior_positions_per_image": inside,
            "boundary_positions_per_image": positions - inside,
            # Sum over output positions, before any grouping along M or N.
            "per_tap_fragments_per_image": positions * per_tap,
            "nhwc_interior_only_fragments_per_image": inside * per_row + (positions - inside) * per_tap,
        }

    def emit_row_run(self, builder, row, rows, ky, kx, channel, columns):
        """Emit an exact same-output-row run predicate through a 64-bit builder.

        ``rows`` and ``columns`` are positive static transfer extents. Other
        coordinates may be builder values. All runtime coordinates and the
        complete input rectangle are checked before a caller may use the run.
        No input-payload read or target instruction is emitted here.
        """
        if any(type(x) is not int or x <= 0 or x >= 2**63 for x in (rows, columns)):
            raise ValueError("window row run needs positive static transfer extents")
        batch, height, width, channels = self.input_shape
        kh, kw = self.kernel
        sh, sw = self.stride
        dh, dw = self.dilation
        top, left, _, _ = self.padding
        oh, ow = self.output_spatial
        if columns > channels:
            raise ValueError("window row run exceeds the input channel extent")
        if rows > ow:
            return {"predicate": False, "first_element": 0, "row_stride_elements": channels * sw}
        image = builder.op("udiv", row, oh * ow)
        y = builder.op("urem", builder.op("udiv", row, ow), oh)
        x = builder.op("urem", row, ow)
        iy = builder.op("add", builder.op("sub", builder.op("mul", y, sh), top), builder.op("mul", ky, dh))
        ix = builder.op("add", builder.op("sub", builder.op("mul", x, sw), left), builder.op("mul", kx, dw))
        last_x = builder.op("add", ix, (rows - 1) * sw)
        checks = (
            builder.cmp("ult", row, batch * oh * ow),
            builder.cmp("ule", x, ow - rows),
            builder.cmp("ult", ky, kh),
            builder.cmp("ult", kx, kw),
            builder.cmp("ule", channel, channels - columns),
            builder.cmp("ult", iy, height),
            builder.cmp("ult", ix, width),
            builder.cmp("ult", last_x, width),
        )
        predicate = checks[0]
        for value in checks[1:]:
            predicate = builder.op("and", predicate, value, "i1")
        first = builder.op("add", builder.op("mul", image, height), iy)
        first = builder.op("add", builder.op("mul", first, width), ix)
        first = builder.op("add", builder.op("mul", first, channels), channel)
        return {"predicate": predicate, "first_element": first, "row_stride_elements": channels * sw}
