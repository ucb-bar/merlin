"""What nv_small computes: one operation is one hardware layer.

A layer reads its settings from the CSRs of the blocks it uses. Copy 0 of such a CSR is the register group of the next layer,
and ``D_`` writes reach only this copy. The launch of a block uses it up: the hardware goes on with the other group, so the two
copies trade places. Each operation therefore ends with the ``S_POINTER`` writes that select this other group. Its settings
are those of the layer before the last one, and only what differs has to be written.

``conv_group``, ``sdp_group``, ``sdp_rdma_group`` and ``pdp_group`` say on which group the layer runs. A block starts with group
0 after reset and changes with each of its launches. The ``D_`` writes of a layer have to wait until this group has finished its
last layer.
"""

ATOM = 8
AXES = ("row", "column", "channel")
CUBE = ["channel / 8", "row", "column", "channel % 8"]
CONVOLUTION = ("CDMA", "CSC", "CMAC_A", "CMAC_B", "CACC")
GROUPS = {**dict.fromkeys(CONVOLUTION, "conv_group"), "SDP": "sdp_group", "SDP_RDMA": "sdp_rdma_group", "PDP": "pdp_group",
          "PDP_RDMA": "pdp_group"}
FROM_ZERO = "0 for the first layer after reset, then 1, 0, and so on."
ARGUMENTS = {
    "conv_group": f"Register group of CDMA, CSC, CMAC_A, CMAC_B and CACC: {FROM_ZERO}",
    "sdp_group": f"Register group of SDP: {FROM_ZERO}", "sdp_rdma_group": f"Register group of SDP_RDMA: {FROM_ZERO}",
    "pdp_group": f"Register group of PDP and PDP_RDMA: {FROM_ZERO}",
    "x_line": "Bytes from one line of x to the next, a multiple of 8. They are 8 * columns if the lines are packed.",
    "b_line": "Bytes from one line of b to the next, as for x.", "y_line": "Bytes from one line of y to the next, as for x.",
    "x_rows": "Lines of x.", "x_columns": "Columns of x.", "data_banks": "CBUF banks for x, at least 1.",
    "weight_banks": "CBUF banks for the kernels, at least 1.",
    "stride_rows": "Lines that a window moves.", "stride_columns": "Columns that a window moves.",
    "dilation_rows": "Lines of x from one kernel line to the next.", "dilation_columns": "Columns of x from one kernel column to the next.",
    "window_rows": "Lines of a window.", "window_columns": "Columns of a window.",
    "pad_top": "Lines added above x.", "pad_left": "Columns added left of x.", "pad_bottom": "Lines added below x.",
    "pad_right": "Columns added right of x.",
    "bias": "Address of the low halves of the bias, one INT16 for each kernel: (bias + 32768) % 65536 - 32768. BRDMA reads them for the "
            "BS stage.",
    "bias_high": "Address of the high halves of the bias, one INT16 for each kernel: (bias + 32768) // 65536. NRDMA reads them for the BN "
                 "stage, which shifts them left by 16 bits.",
}


def settings(block, **fields):
    """The registers of the group that configures the next layer."""
    return {f"{block.lower()}[0].{name}": value for name, value in fields.items()}


def launch(*blocks):
    """Start these blocks in order, and go on with their other register groups."""
    csrs = [block.lower() for block in blocks]
    return {
        "instructions": [*(f"{block}_D_OP_ENABLE" for block in blocks), *(f"{block}_S_POINTER" for block in blocks)],
        "fields": {**{f"{block}_D_OP_ENABLE.op_en": 1 for block in blocks},
                   **{f"{block}_S_POINTER.producer": f"1 - {GROUPS[block]}" for block in blocks}},
        "csr_writes": {f"{csr}[{one}]": f"{csr}[{1 - one}]" for csr in csrs for one in (0, 1)},
    }


def operation(csrs, blocks, operands, *, steps, formats, unit, constants=None, limits=None, layout=None, storage=None, texts=None,
              **more):
    """A row that reads exactly the registers it sets. Its arguments are the known names in its expressions, and ``texts`` says something
    else about some of them."""
    words = " ".join(str(value) for part in (csrs, launch(*blocks)["fields"], limits or {}, steps, operands) for value in (
        part.values() if isinstance(part, dict) else part))
    row = {"unit": unit, "steps": steps, "operands": operands, "results": ["y"], **launch(*blocks), "csr_reads": list(csrs), "csrs": csrs,
           "arguments": {name: text for name, text in (ARGUMENTS | (texts or {})).items() if name in words}, "formats": formats,
           "storage": {name: ["host"] for name in operands if operands[name]} | (storage or {}), "layout": layout or {}, **more}
    return row | ({"constants": constants} if constants else {}) | ({"limits": limits} if limits else {})


SCALE = {"cvt_scale": "16384 + scale % 16384", "cvt_shift": "63 - (scale >> 14)"}
UNSCALED = {"cvt_scale": 1, "cvt_shift": 0}
SCALED_BEFORE = {"cvt_scale": 1, "cvt_shift": 16}
RATIO_EXPONENT = "(ratio >> 14) % 32"
SCALED = ["mul", "quantize"]
ONE_PIXEL = ("The surfaces of a cube with one line and one column have to follow each other: a pitch of 8 bytes, or 16 for int16. In the last "
             "group of y, the bytes of the channels that do not exist can have any value.")


def cube(rows, columns, channels):
    return {"width": f"{columns} - 1", "height": f"{rows} - 1", "channel": f"{channels} - 1"}


def surface(prefix, address, line, pitch):
    return {f"{prefix}_base_addr_low": address, f"{prefix}_line_stride": line, f"{prefix}_surface_stride": pitch}


def stage(name, *, alu=None, factor=None, relu=False, shift=0, right=0):
    """The settings of the stage BS or BN. ``alu`` is (algorithm, source), and ``factor`` is the source of the second factor. A source is
    "memory" or an expression. That of ``alu`` is shifted left by ``shift`` bits first, and the product right by ``right`` bits."""
    if alu is None and factor is None and not relu:
        return {f"{name}_bypass": 1}
    found = {"bypass": 0, "alu_bypass": int(alu is None), "mul_bypass": int(factor is None), "mul_prelu": 0,
             "relu_bypass": int(not relu), "mul_shift_value": right}
    if alu is not None:
        found |= {"alu_algo": {"max": 0, "min": 1, "add": 2}[alu[0]], "alu_src": int(alu[1] == "memory"),
                  "alu_shift_value": shift}
        if alu[1] != "memory":
            found["alu_operand"] = alu[1]
    if factor is not None:
        found |= {"mul_src": int(factor == "memory")}
        if factor != "memory":
            found["mul_operand"] = factor
    return {f"{name}_{key}": value for key, value in found.items()}


def output(size, line, *, flying, scale=SCALE, bs=None, bn=None):
    """SDP writes the cube y to memory."""
    return settings("sdp", **cube(*size), **surface("dst", "y", line, "y.pitch"), **stage("bs", **(bs or {})), **stage("bn", **(bn or {})),
                    flying_mode=int(flying), output_dst=0, winograd=0, nan_to_zero=0, dst_ram_type=1, proc_precision=0, out_precision=0,
                    cvt_offset=0, **scale)


def reader(size, *, flying, bs=None, bn=None):
    """SDP_RDMA reads x, unless it comes from CACC, and the operands of the stages BS and BN: (use, bytes of an element, one for each
    element or channel, address, line stride, surface stride). One for each channel is read in one piece, and the strides of its cube
    only have to be those of a packed pixel."""
    found = {**cube(*size), "flying_mode": int(flying), "winograd": 0, "in_precision": 0, "proc_precision": 0, "out_precision": 0,
             "brdma_disable": int(bs is None), "nrdma_disable": int(bn is None)}
    if not flying:
        found |= {**surface("src", "x", "x_line", "x.pitch"), "src_ram_type": 1}
    for part, dma, operand in (("bs", "brdma", bs), ("bn", "nrdma", bn)):
        if operand is not None:
            use, width, mode, *place = operand
            found |= {f"{dma}_data_use": {"mul": 0, "alu": 1, "both": 2}[use], f"{dma}_data_mode": {"channel": 0, "element": 1}[mode],
                      f"{dma}_ram_type": 1, **surface(part, *place)}
            found |= {} if width is None else {f"{dma}_data_size": width - 1}
    return settings("sdp_rdma", **found)


def element_wise():
    """Layers that read a cube from memory, compute on every element and write a cube of the same size."""
    blocks, rows = ("SDP", "SDP_RDMA"), {}

    def add(name, steps, *, b=None, use=None, scalars=(), relu=False, scaled=True, **stages):
        """``b`` has the indices of an operand in memory, and ``use`` says which part of the BS stage takes it."""
        operands = {"x": [*AXES], **({"b": b} if b else {}), **{key: [] for key in scalars}, **({"zero": []} if relu else {}),
                    **({"scale": []} if scaled else {}), "y": [*AXES]}
        place = None if not b else (use, None, "element", "b", "b_line", "b.pitch") if b == [*AXES] else (
            use, None, "channel", "b", 16, 16)
        fixed = {"x": "int8", "y": "int8", **dict.fromkeys(scalars, "int16"), **({"zero": "int8"} if relu else {}),
                 **({"scale": "scale"} if scaled else {})}
        sizes = {"int8": 1, "int16": 2} if scaled and b == [*AXES] else {"int8": 1} if b == [*AXES] else {"int16": 2}
        formats = [fixed] if not b else [
            {**fixed, "b": kind, "csrs": settings("sdp_rdma", brdma_data_size=size - 1), "csr_reads": ["sdp_rdma[0].brdma_data_size"]}
            for kind, size in sizes.items()]
        rows[name] = operation(
            {**output(AXES, "y_line", flying=False, scale=SCALE if scaled else UNSCALED, **stages),
             **reader(AXES, flying=False, bs=place)}, blocks, operands, steps=steps + SCALED * scaled, formats=formats, unit="sdp",
            note=ONE_PIXEL, constants={"zero": 0} if relu else None, layout={"x": CUBE, "y": CUBE, **({"b": CUBE} if b == [*AXES] else {})},
            **({"storage": {"low": ["sdp[0].bs_alu_operand"], "high": ["sdp[0].bn_alu_operand"]}} if scalars else {}))

    def scaled_add(name, *limit):
        """BS multiplies x by the factor of ``ratio``, and BN adds b, shifted left. The output conversion takes this shift back, and only
        it rounds."""
        operands = {"x": [*AXES], "ratio": [], "b": [*AXES], **({"zero": []} if limit else {}), "scale": [], "y": [*AXES]}
        shift = f"24 - max({RATIO_EXPONENT}, 1)"
        rows[name] = operation(
            {**output(AXES, "y_line", flying=False, scale={**SCALE, "cvt_shift": f"63 - (scale >> 14) + {shift}"},
                      bs={"factor": f"(16384 * ({RATIO_EXPONENT} > 0) + ratio % 16384) * (1 - 2 * (ratio >> 19)) % 65536"},
                      bn={"alu": ("add", "memory"), "shift": shift, "relu": bool(limit)}),
             **reader(AXES, flying=False, bn=("alu", 1, "element", "b", "b_line", "b.pitch"))}, blocks, operands,
            steps=["mul", "add", *limit, *SCALED], unit="sdp", constants={"zero": 0} if limit else None, layout=dict.fromkeys("xby", CUBE),
            formats=[{"x": "int8", "ratio": "ratio", "b": "int8", **({"zero": "int8"} if limit else {}), "scale": "scale", "y": "int8"}],
            note="A sum of two tensors with a scale each: ``scale`` is that of b, and ``ratio`` is that of x divided by it. A negative ratio "
                 "subtracts x. A ratio is factor / 2**k with k from 0 to 23. BS computes x * factor and BN adds b * 2**k, both exactly, so the "
                 "output conversion scales by scale / 2**k. Its shift ends at 63: a scale below 2**(k - 49) does not go with such a ratio. "
                 + ONE_PIXEL)

    add("scale", [])
    add("scale_relu", ["max"], relu=True, bs={"relu": True})
    add("relu", ["max"], relu=True, scaled=False, bs={"relu": True})
    add("clamp", ["max", "min"], scalars=("low", "high"), scaled=False, bs={"alu": ("max", "low % 65536")},
        bn={"alu": ("min", "high % 65536")})
    add("add", ["add"], b=[*AXES], use="alu", bs={"alu": ("add", "memory")})
    add("add_relu", ["add", "max"], b=[*AXES], use="alu", relu=True, bs={"alu": ("add", "memory"), "relu": True})
    add("maximum", ["max"], b=[*AXES], use="alu", scaled=False, bs={"alu": ("max", "memory")})
    add("minimum", ["min"], b=[*AXES], use="alu", scaled=False, bs={"alu": ("min", "memory")})
    add("multiply", ["mul"], b=[*AXES], use="mul", bs={"factor": "memory"})
    add("add_per_channel", ["add"], b=["channel"], use="alu", bs={"alu": ("add", "memory")})
    add("multiply_per_channel", ["mul"], b=["channel"], use="mul", bs={"factor": "memory"})
    scaled_add("scaled_add")
    scaled_add("scaled_add_relu", "max")
    return rows


def convolution_settings(size, out, kernel, count, *, x, w, stride=(1, 1), dilation=(1, 1), pad=(0, 0)):
    """The settings of CDMA, CSC, CMAC and CACC. ``size`` and ``out`` are the lines, columns and channels of x and y, ``kernel`` the
    lines and columns of a kernel and ``count`` the number of kernels. ``x`` is (address, line stride, surface stride)."""
    (rows, columns, channels), (out_rows, out_columns) = size, out
    entries, bytes_each = f"{columns} * (({channels} + 7) // 8)", f"{kernel[0]} * {kernel[1]} * {channels}"
    after = [f"max(0, ({n} - 1) * {s} + ({k} - 1) * {d} + 1 - {p} - {length})" if s != 1 or p != 0 or k != 1 else 0
             for n, s, k, d, p, length in zip(out, stride, kernel, dilation, pad, (rows, columns))]
    whole = {"conv_mode": 0, "in_precision": 0, "proc_precision": 0, "data_reuse": 0, "weight_reuse": 0, "skip_data_rls": 0,
             "skip_weight_rls": 0, "datain_format": 0, "entries": f"{entries} - 1", "data_bank": "data_banks - 1",
             "weight_bank": "weight_banks - 1", "pad_left": pad[1], "pad_top": pad[0], "pad_value": 0}
    total = f"({bytes_each} * {count} + 7) // 8 * 8"
    return {
        **settings("cdma", **whole, datain_width=f"{columns} - 1", datain_height=f"{rows} - 1", datain_channel=f"{channels} - 1",
                   datain_ram_type=1, datain_addr_low_0=x[0], line_stride=x[1], surf_stride=x[2],
                   line_packed=f"{x[1]} == 8 * {columns}", grains=0, byte_per_kernel=f"{bytes_each} - 1", weight_kernel=f"{count} - 1",
                   weight_ram_type=1, weight_addr_low=w, weight_bytes=total, mean_format=0, cvt_en=0,
                   conv_x_stride=f"{stride[1]} - 1", conv_y_stride=f"{stride[0]} - 1", pad_right=after[1], pad_bottom=after[0]),
        **settings("csc", **whole, datain_width_ext=f"{columns} - 1", datain_height_ext=f"{rows} - 1",
                   datain_channel_ext=f"{channels} - 1", y_extension=0, weight_width_ext=f"{kernel[1]} - 1",
                   weight_height_ext=f"{kernel[0]} - 1", weight_channel_ext=f"{channels} - 1", weight_kernel=f"{count} - 1", weight_bytes=total,
                   dataout_width=f"{out_columns} - 1", dataout_height=f"{out_rows} - 1", dataout_channel=f"{count} - 1",
                   atomics=f"{out_columns} * {out_rows} - 1", rls_slices=f"{rows} - 1", conv_x_stride_ext=f"{stride[1]} - 1",
                   conv_y_stride_ext=f"{stride[0]} - 1", x_dilation_ext=f"{dilation[1]} - 1", y_dilation_ext=f"{dilation[0]} - 1"),
        **settings("cmac_a", conv_mode=0, proc_precision=0), **settings("cmac_b", conv_mode=0, proc_precision=0),
        **settings("cacc", conv_mode=0, proc_precision=0, dataout_width=f"{out_columns} - 1", dataout_height=f"{out_rows} - 1",
                   dataout_channel=f"{count} - 1", clip_truncate=0),
    }, {"CBUF_BANKS": ["data_banks + weight_banks"], "CBUF_BANK_ENTRIES": [
        f"({entries} * {rows} + data_banks - 1) // data_banks",
        f"({bytes_each} * min({count}, 8) + 8 * weight_banks - 1) // (8 * weight_banks)"]}


HALVES = (" A stage of SDP adds 16 bits, so the bias is in memory as two arrays of INT16, both in the order of the kernels: bias = low + "
          "65536 * high, and low has a sign. Each array is read in one piece and in whole groups of eight. A layer that begins with the "
          "kernel i, a multiple of 8, reads from bias + 2 * i and bias_high + 2 * i. BS adds the low halves before BN adds the high ones. "
          "In this order the result is exact whenever sum + bias fits into int32: the features and the kernel of a sum share 32 banks, so "
          "it is at most 2**30 and has room for a low half. A bias above 2147450879 has no such halves.")


PAIRS = {
    "bias": "Address of the pairs (low, mantissa) of INT16, one for each kernel. BRDMA reads them for the BS stage.",
    "scale": "Address of the pairs (high, power) of INT16, one for each kernel. NRDMA reads them for the BN stage.",
}
PER_CHANNEL = (" BS and BN each add an INT16 to a channel and multiply it by another one, so the bias and the scale of a kernel are in "
               "memory as two pairs of INT16: (low, mantissa) at bias, and (high, power) at scale. Each array has the pairs in the order of "
               "the kernels, is read in one piece and in whole groups of eight pairs. A layer that begins with the kernel i, a multiple of "
               "8, reads from bias + 4 * i and scale + 4 * i. The host computes the four numbers, each rounded to the nearest integer: "
               "power is the first of 1, 2, 4, ..., 2**14 for which mantissa = scale * 2**31 / power is at most 32767. Then high = bias * "
               "mantissa / 2**30 and low = bias - high * 2**30 / mantissa, both limited to INT16. A scale has to be at least 0 and below "
               "1/4. The layer computes first = (sum + low) * mantissa / 2**15 in BS, second = (first + high * 2**15) * power in BN, and "
               "second / 2**16 in the output conversion. The first and the last of them are rounded, with halves away from zero. The result "
               "is at most 1 away from int8(round((sum + bias) * scale)), for every bias if the kernels have up to 32768 weights each, and "
               "else for one of up to 2**30 in size.")


def with_bias_and_relu(name, kind, operands, base, limits, out, count, line, layout, note):
    """The rows of a product: SDP can add a bias to each channel and apply relu before it scales the sum. BS adds the low half of the bias
    and BN the high one. In two more rows each channel also has a scale of its own."""
    halves = {stage: ("alu", 2, "channel", address, 16, 16) for stage, address in (("bs", "bias"), ("bn", "bias_high"))}
    for bias in (False, True):
        for relu in (False, True):
            blocks = ("SDP", *(["SDP_RDMA"] if bias else []), "CACC", "CMAC_B", "CMAC_A", "CSC", "CDMA")
            read = reader((*out, count), flying=True, **halves) if bias else {}
            stages = {"bs": {"alu": ("add", "memory")}, "bn": {"alu": ("add", "memory"), "shift": 16, "relu": relu}} if bias else {
                "bs": {"relu": relu}}
            *factors, result = operands.items()
            yield f"{name}{'_bias' * bias}{'_relu' * relu}", operation(
                {**output((*out, count), line, flying=True, **stages), **read, **base}, blocks,
                {**dict(factors), **({"bias": [count]} if bias else {}), **({"zero": []} if relu else {}), "scale": [],
                 **dict([result])},
                steps=[kind, *(["add"] if bias else []), *(["max"] if relu else []), *SCALED], unit="convolution", limits=limits,
                formats=[{**dict.fromkeys([key for key, _ in factors], "int8"), "y": "int8", "scale": "scale",
                          **({"bias": "int32"} if bias else {}), **({"zero": "int32"} if relu else {})}],
                constants={"zero": 0} if relu else None, layout=layout,
                note=note + (HALVES if bias else ""))
    pairs = {stage: ("both", 2, "channel", address, 32, 32) for stage, address in (("bs", "bias"), ("bn", "scale"))}
    for relu in (False, True):
        *factors, result = operands.items()
        stages = {"bs": {"alu": ("add", "memory"), "factor": "memory", "right": 15},
                  "bn": {"alu": ("add", "memory"), "factor": "memory", "shift": 15, "relu": relu}}
        yield f"{name}_per_channel{'_relu' * relu}", operation(
            {**output((*out, count), line, flying=True, scale=SCALED_BEFORE, **stages), **reader((*out, count), flying=True, **pairs), **base},
            ("SDP", "SDP_RDMA", "CACC", "CMAC_B", "CMAC_A", "CSC", "CDMA"),
            {**dict(factors), "bias": [count], **({"zero": []} if relu else {}), "scale": [count], **dict([result])},
            steps=[kind, "add", *(["max"] if relu else []), *SCALED], unit="convolution", limits=limits, texts=PAIRS, tolerance="per_channel",
            formats=[{**dict.fromkeys([key for key, _ in factors], "int8"), "y": "int8", "bias": "int32", "scale": "channel_scale",
                      **({"zero": "int32"} if relu else {})}],
            constants={"zero": 0} if relu else None, layout=layout, note=note + PER_CHANNEL)


def products():
    exact = ("The kernels are packed without gaps: the last group has fewer than eight kernels and the last channels of a kernel fewer than "
             "eight bytes, if their numbers are no multiples of eight. Only the end is filled up to a multiple of eight bytes. CACC "
             "sums in 34 bits and hands SDP a sum saturated to 32. The features of a layer have to fit in their banks. The kernels stream "
             "through theirs, which only have to hold one group of eight. " + ONE_PIXEL)
    base, limits = convolution_settings(
        ("x_rows", "x_columns", "channel"), ("row", "column"), ("kernel_row", "kernel_column"), "kernel", x=("x", "x_line", "x.pitch"), w="w",
        stride=("stride_rows", "stride_columns"), dilation=("dilation_rows", "dilation_columns"), pad=("pad_top", "pad_left"))
    image = [f"{axis} * stride_{axis}s + kernel_{axis} * dilation_{axis}s - {pad}" for axis, pad in (("row", "pad_top"), ("column", "pad_left"))]
    yield from with_bias_and_relu(
        "convolution", "conv_2d_nhwc_hwcf",
        {"x": [*image, "channel"], "w": ["kernel_row", "kernel_column", "channel", "kernel"], "y": ["row", "column", "kernel"]}, base, limits,
        ("row", "column"), "kernel", "y_line",
        {"w": ["kernel / 8", "channel / 8", "kernel_row", "kernel_column", "kernel % 8", "channel % 8"],
         "y": ["kernel / 8", "row", "column", "kernel % 8"]},
        "x is a cube of x_rows, x_columns and channel: groups of eight channels x.pitch bytes apart, each with lines x_line bytes apart. An "
        "element outside of it counts as 0. " + exact)
    base, limits = convolution_settings((1, "m", "k"), (1, "m"), (1, 1), "n", x=("a", "8 * m", "a.pitch"), w="b")
    yield from with_bias_and_relu(
        "matmul", "matmul", {"a": ["m", "k"], "b": ["k", "n"], "y": ["m", "n"]}, base, limits, (1, "m"), "n", "8 * m",
        {"a": ["k / 8", "m", "k % 8"], "b": ["n / 8", "k / 8", "n % 8", "k % 8"], "y": ["n / 8", "m", "n % 8"]},
        "A convolution with 1x1 kernels over an image with one line of m pixels. The same product can use an image with several lines. " + exact)


def pooling():
    window = {axis: (f"window_{axis}s", f"stride_{axis}s") for axis in ("row", "column")}
    pads = {"row": ("pad_top", "pad_bottom"), "column": ("pad_left", "pad_right")}

    lines = "(window_rows + stride_rows - 1) // stride_rows"

    def csrs(method):
        size = {"cube_in_width": "x_column - 1", "cube_in_height": "x_row - 1", "cube_in_channel": "channel - 1"}
        shared = {**size, **surface("src", "x", "x_line", "x.pitch"), "input_data": 0, "split_num": 0, "flying_mode": 1,
                  "kernel_width": "window_columns - 1", "kernel_stride_width": "stride_columns - 1"}
        return {
            **settings("pdp_rdma", **shared, src_ram_type=1, pad_width="pad_left"),
            **settings("pdp", **shared, cube_out_width="column - 1", cube_out_height="row - 1", cube_out_channel="channel - 1",
                       pooling_method=method, kernel_height="window_rows - 1", kernel_stride_height="stride_rows - 1",
                       pad_left="pad_left", pad_top="pad_top", pad_right="pad_right", pad_bottom="pad_bottom",
                       **surface("dst", "y", "y_line", "y.pitch"), dst_ram_type=1,
                       **({} if method else {f"recip_kernel_{side}": f"(65536 + window_{axis}s // 2) // window_{axis}s"
                                             for side, axis in (("width", "column"), ("height", "row"))}
                          | {f"pad_value_{times}x": 0 for times in range(1, 8)}))}

    for name, kind, method, outside in (("average_pool", "mean", 0, 0), ("max_pool", "max", 1, -128), ("min_pool", "min", 2, 127)):
        yield name, operation(
            csrs(method), ("PDP", "PDP_RDMA"), {"x": ["x_row", "x_column", "channel"], "y": [*AXES]}, unit="pdp",
            steps=[{"kind": "pad", "attributes": {"amounts": {f"x_{axis}": [*pads[axis]] for axis in pads}, "value": outside}},
                   *([] if method else ["cast"]),
                   {"kind": f"pooling_nhwc_{kind}", "attributes": {"window": [size for size, _ in window.values()],
                                                                   "strides": [stride for _, stride in window.values()]}},
                   *([] if method else ["quantize"])],
            formats=[{"x": "int8", "y": "int8"}], layout={"x": ["channel / 8", "x_row", "x_column", "channel % 8"], "y": CUBE},
            limits={"POOL_COLUMNS": [f"column * (1 + ({lines} > 1) + 2 * ({lines} > 2) + 4 * ({lines} > 4))"]},
            note="A pad has to be smaller than the window. " + (
                "Added elements take no part in the result." if method else
                "Added elements count as 0. The sum is multiplied by the reciprocal of the columns and rounded, and then by "
                "that of the lines and rounded again."), **({} if method else {"tolerance": "average"}))


def operations():
    return {**dict(products()), **element_wise(), **dict(pooling())}
