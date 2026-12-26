"""The state Gemmini keeps between commands, and what its commands compute in which formats."""

# region 1. State

IDENTITY_SCALE = 0x3F800000  # 1.0 as binary32
KEEP_SCALE = 0xFFFFFFFF

MESH = ("dataflow", "activation", "transpose_a", "transpose_b", "input_shift", "relu6_shift",
        "accumulator_scale_bits")
STRIDES = ("a_stride", "c_stride")
LOAD = ("shrink", "pixel_repeats", "block_stride", "scale_bits", "host_stride_bytes")
POOL = ("pool_stride", "pool_size", "upper_padding", "left_padding", "pool_out_dim", "pool_out_rows",
        "pool_out_columns", "out_rows", "out_columns")
STORE = ("activation", *POOL, "host_stride_bytes")
SCALE = "accumulator_scale_bits"


def _widths(layout, names):
    known = {field.name: field.width for field in layout.rs1 + layout.rs2}
    return {name: known[name] for name in names}


def csrs(config):
    return {
        "mesh_settings": {"meaning": "Dataflow, transposes, shift and row strides of the mesh.",
                          "fields": _widths(config.execute, MESH + STRIDES)},
        "load_settings": {
            "meaning": "Host and local row strides, scale and element width of MVIN (0), MVIN2 (1) and MVIN3 (2).",
            "count": 3, "fields": _widths(config.load, LOAD)},
        "store_settings": {"meaning": "Host row stride, activation, scale and pooling window of MVOUT.",
                           "fields": _widths(config.store, (*STORE, SCALE))},
    }


def _write(csr, names, **condition):
    """A command sets these CSR fields from its fields of the same name."""
    return {"csr": csr, "fields": {name: name for name in names}, **condition}


CONFIG_EXECUTE = (_write("mesh_settings", MESH, unless={"strides_only": 1}), _write("mesh_settings", STRIDES))
CONFIG_LOAD = (_write("load_settings", LOAD, index="state"),)
CONFIG_STORE = (_write("store_settings", STORE), _write("store_settings", (SCALE,), unless={SCALE: KEEP_SCALE}))

# endregion

# region 2. Operations

TILE = ["row", "column"]
MATMUL = {"kind": "matmul", "unit": "mesh", "init": "c", "results": ["c"], "product": "mesh",
          "operands": {"a": ["m", "k"], "b": ["k", "n"], "c": ["m", "n"]}}
WEIGHT_STATIONARY = {"mesh_settings.dataflow": 1, "mesh_settings.transpose_a": 0, "mesh_settings.transpose_b": 0}
NO_OPERAND = {"row": 0x3FFF, "garbage": 1, "norm_command": 7, "read_full": 1, "accumulate": 1, "is_accumulator": 1}
MESH_READS = [f"mesh_settings.{name}" for name in ("dataflow", "transpose_a", "transpose_b", *STRIDES)]


def local(prefix, row, rows, columns, **flags):
    """The fields of one local operand: its first row, its shape, and the address flags, which are 0."""
    values = {"row": row, "garbage": 0, "norm_command": 0, "read_full": 0, "accumulate": 0, "is_accumulator": 0,
              "rows": rows, "columns": columns, **flags}
    return {f"{prefix}_{key}": value for key, value in values.items() if value is not None}


def tile_layout(dim, **operands):
    """A tile has one local row for each index in front."""
    return {name: [first, f"{second} % {dim}"] for name, (first, second) in operands.items()}


def block_layout(dim, stride):
    """Blocks of columns as wide as the mesh, one below the other."""
    return [f"column / {dim}", f"row % {stride}", f"column % {dim}"]


def tile_matmuls(dim):
    """One mesh tile. PRELOAD names the weights and the result, the compute command the activations."""
    tile = {**MATMUL, "csr_reads": MESH_READS, "csrs": WEIGHT_STATIONARY,
            "layout": tile_layout(dim, a="mk", b="kn", c="mn"),
            "formats": [{"a": "int8", "b": "int8", "c": "int32"}]}

    def room(**rows):
        """The rows each scratchpad operand takes. The result has m rows in the accumulator."""
        return {"MESH_DIM": ["m", "n", "k"], "ACCUMULATOR_ROWS": ["c + m"],
                "SCRATCHPAD_ROWS": [f"{name} + {count}" for name, count in rows.items()]}

    def operands(compute, weights):
        return {**weights, **local("PRELOAD.destination", "c", "m", "n", accumulate=None, is_accumulator=1),
                **local(f"{compute}.a", "a", "m", "k"), **local(f"{compute}.b", **NO_OPERAND, rows=dim, columns=dim)}

    plain = {**tile, "instructions": ["PRELOAD", "COMPUTE_PRELOADED"],
             "fields": operands("COMPUTE_PRELOADED", local("PRELOAD.preload", "b", "k", "n")),
             "storage": {"a": ["scratchpad"], "b": ["scratchpad"], "c": ["accumulator"]}, "limits": room(a="m", b="k")}

    def transposed(name, index):
        """One operand is stored transposed. The commands still give its shape as the product sees it."""
        return {**plain, "operands": {**plain["operands"], name: index},
                "layout": {**plain["layout"], **tile_layout(dim, **{name: index})},
                "limits": room(**{"a": "m", "b": "k", name: index[0]}),
                "csrs": {**plain["csrs"], f"mesh_settings.transpose_{name}": 1}}

    return {
        "tile_matmul": plain,
        "tile_matmul_transposed_a": transposed("a", ["k", "m"]),
        "tile_matmul_transposed_b": transposed("b", ["n", "k"]),
        "tile_matmul_resident": {**tile, "instructions": ["PRELOAD", "COMPUTE_ACCUMULATE"],
                                 "fields": operands("COMPUTE_ACCUMULATE", local(
                                     "PRELOAD.preload", **NO_OPERAND, rows=dim, columns=dim)),
                                 "storage": {"a": ["scratchpad"], "c": ["accumulator"]}, "limits": room(a="m"),
                                 "note": "The weights are those that the previous tile left in the mesh."},
    }


def transfer(memory, operand, dim, stride):
    """The room one transfer takes: rows of the mesh, and local rows up to the last block of columns.

    The number of bytes in a row depends on the format, so the format rows give it."""
    return {"MESH_DIM": ["row"], memory: [f"{operand} + ((column + {dim - 1}) // {dim} - 1) * {stride} + row"]}


def row_bytes(size):
    return {"limits": {"DMA_MAX_BYTES": [f"{size} * column"]}}


def loads(mnemonic, stream, suffix, dim):
    """What one load command does. Its stream decides the scale and the element width."""
    scale, shrink = f"load_settings[{stream}].scale_bits", f"load_settings[{stream}].shrink"
    base = {"unit": "load", "instructions": [mnemonic], "results": ["y"], "csr_reads": [f"load_settings[{stream}]"],
            "arguments": {"block_stride": "Local rows from one block of columns, as wide as the mesh, to the next. At "
                                          "least row, also for a single block."},
            "layout": {"y": block_layout(dim, "block_stride")}}
    # Every use passes its own pitches.
    pitch = {f"load_settings[{stream}].host_stride_bytes": "x.pitch", f"load_settings[{stream}].block_stride": "block_stride",
             f"load_settings[{stream}].pixel_repeats": 1}
    scaled = {**pitch, f"load_settings[{stream}].host_stride_bytes": "a.pitch"}
    identity = {scale: IDENTITY_SCALE}
    scratchpad, accumulator = (transfer(memory, "y", dim, "block_stride") for memory in (
        "SCRATCHPAD_ROWS", "ACCUMULATOR_ROWS"))

    def fields(source, **flags):
        return {f"{mnemonic}.host_address": source, **local(f"{mnemonic}.destination", "y", "row", "column", **flags)}

    return {
        f"move_in{suffix}": {
            "kind": "copy", **base, "operands": {"x": TILE, "y": TILE}, "fields": fields("x"),
            "storage": {"x": ["host"], "y": ["scratchpad"]}, "csrs": {**pitch, **identity, shrink: 0},
            "limits": scratchpad, "formats": [{"x": "bytes", "y": "bytes", **row_bytes(1)}]},
        f"move_in_scaled{suffix}": {
            "steps": ["mul", "quantize"], **base, "operands": {"a": TILE, "b": [], "y": TILE}, "fields": fields("a"),
            "storage": {"a": ["host"], "b": [scale], "y": ["scratchpad"]}, "csrs": {**scaled, scale: "b", shrink: 0},
            "limits": scratchpad, "formats": [{"a": "int8", "b": "fp32", "y": "int8", **row_bytes(1)}]},
        f"load_accumulator{suffix}": {
            "kind": "copy", **base, "operands": {"x": TILE, "y": TILE},
            "fields": fields("x", is_accumulator=1),
            "storage": {"x": ["host"], "y": ["accumulator"]}, "csrs": {**pitch, **identity}, "limits": accumulator,
            "formats": [{"x": "int32", "y": "int32", "csrs": {shrink: 0}, **row_bytes(4)},
                        {"x": "int8", "y": "int32", "csrs": {shrink: 1}, **row_bytes(1)}]},
        f"accumulate{suffix}": {
            "kind": "add", **base, "operands": {"a": TILE, "b": TILE, "y": TILE},
            "fields": fields("a", is_accumulator=1, accumulate=1),
            "storage": {"a": ["host"], "b": ["accumulator"], "y": ["accumulator"]}, "csrs": {**scaled, **identity},
            "limits": accumulator,
            "formats": [{"a": "int32", "b": "int32", "y": "int32", "csrs": {shrink: 0}, **row_bytes(4)},
                        {"a": "int8", "b": "int32", "y": "int32", "csrs": {shrink: 1}, **row_bytes(1)}],
            "note": "b and y are the same accumulator rows."},
    }


def stores(dim):
    """MVOUT copies bytes, or narrows the accumulator with the scale and activation of the store register."""
    scale = f"store_settings.{SCALE}"
    base = {"unit": "store", "instructions": ["MVOUT"], "results": ["y"], "layout": {"x": block_layout(dim, dim)}}
    scratchpad, accumulator = (transfer(memory, "x", dim, dim) for memory in ("SCRATCHPAD_ROWS", "ACCUMULATOR_ROWS"))

    def fields(**flags):
        return {"MVOUT.host_address": "y", **local("MVOUT.source", "x", "row", "column", **flags)}

    full, narrow = (fields(is_accumulator=1, read_full=bit) for bit in (1, 0))
    flat = {"csr_reads": ["store_settings.pool_stride", "store_settings.host_stride_bytes"],
            "csrs": {"store_settings.pool_stride": 0, "store_settings.host_stride_bytes": "y.pitch"}}
    tile = {"operands": {"x": TILE, "scale": [], "y": TILE}, "fields": narrow,
            "storage": {"x": ["accumulator"], "scale": [scale], "y": ["host"]},
            "csr_reads": [*flat["csr_reads"], "store_settings.activation", scale], "limits": accumulator,
            "formats": [{"x": "int32", "scale": "fp32", "y": "int8", **row_bytes(1)}]}
    pooling = {"pool_stride": "stride", "pool_size": "window", "pool_out_rows": "row", "pool_out_columns": "column",
               "pool_out_dim": "y.pitch / pixel_bytes", "out_rows": "x_row", "out_columns": "x_column",
               "upper_padding": "upper_padding", "left_padding": "left_padding", "host_stride_bytes": "pixel_bytes"}
    # The image goes on with zeros as far as the last window reaches.
    amounts = {f"x_{index}": [padding, f"({index} - 1) * stride + window - {padding} - x_{index}"]
               for index, padding in (("row", "upper_padding"), ("column", "left_padding"))}
    return {
        "move_out": {"kind": "copy", **base, **flat, "operands": {"x": TILE, "y": TILE},
                     "fields": fields(), "limits": scratchpad, "storage": {"x": ["scratchpad"], "y": ["host"]},
                     "formats": [{"x": "bytes", "y": "bytes", **row_bytes(1)}]},
        "store_sum": {"kind": "copy", **base, **flat, "operands": {"x": TILE, "y": TILE}, "fields": full,
                      "limits": accumulator, "storage": {"x": ["accumulator"], "y": ["host"]},
                      "formats": [{"x": "int32", "y": "int32", **row_bytes(4)}]},
        "store_scaled": {"steps": ["mul", "quantize"], **base, **tile,
                         "csrs": {**flat["csrs"], "store_settings.activation": 0, scale: "scale"}},
        "store_scaled_relu": {"steps": ["max", "mul", "quantize"], **base, **tile,
                              "operands": {"x": TILE, "zero": [], "scale": [], "y": TILE}, "constants": {"zero": 0},
                              "formats": [{**tile["formats"][0], "zero": "int32"}],
                              "csrs": {**flat["csrs"], "store_settings.activation": 1, scale: "scale"},
                              "note": "The RTL applies relu before the scale and Spike after it, so they differ for a "
                                      "negative scale."},
        "store_max_pool": {
            "steps": [{"kind": "pad", "attributes": {"amounts": amounts, "value": 0}},
                      {"kind": "pooling_nhwc_max", "attributes": {"window": ["window"] * 2, "strides": ["stride"] * 2}}],
            **base, "storage": {"x": ["scratchpad"], "y": ["host"]},
            "operands": {"x": ["x_row", "x_column", "channel"], "y": ["row", "column", "channel"]},
            "layout": {"x": ["x_row", "x_column", f"channel % {dim}"], "y": ["row", "column", "channel % pixel_bytes"]},
            "arguments": {"window": "Rows and columns of a window.", "stride": "Pixels from one window to the next.",
                          "upper_padding": "Rows of zeros above the image.", "left_padding": "Columns of zeros left of it.",
                          "pixel_bytes": "Bytes from one pixel to the next in host memory."},
            "fields": {"MVOUT.host_address": "y", **local("MVOUT.source", "x", None, "channel")},
            "csr_reads": [f"store_settings.{name}" for name in pooling],
            "csrs": {f"store_settings.{name}": value for name, value in pooling.items()},
            "limits": {"MESH_DIM": ["channel"], "MAX_POOL_WINDOW": ["window", "stride"],
                       "SCRATCHPAD_ROWS": ["x + x_row * x_column"]},
            "formats": [{"x": "int8", "y": "int8"}],
            "note": "One local row holds the channels of one pixel. A stride above 0 turns pooling on. Padding counts as 0 and "
                    "not as the smallest number."},
    }


def loops(dim):
    """The hardware loops. Merlin's compiler does not emit them, but programs that use them can be described."""
    streams = [f"load_settings[{stream}]" for stream in range(3)]
    width = {"int8": 1, "int32": 4}  # the loop counts row pitches in elements
    straight = {"LOOP_WS.transpose_a": 0, "LOOP_WS.transpose_b": 0}

    def bounds(m, n, k):
        """The loop counts tiles, and the padding of the last one."""
        sizes = {"i": m, "j": n, "k": k}
        return {f"LOOP_WS_CONFIG_BOUNDS.{name}": value for axis, size in sizes.items() for name, value in (
            (f"max_{axis}", f"({size} + {dim - 1}) // {dim}" if size else 1),
            (f"pad_{axis}", f"-{size} % {dim}" if size else 0))}

    def rows(*sizes):
        """Local rows of a matrix that is a whole number of tiles in both directions."""
        return " * ".join([*(f"(({size} + {dim - 1}) // {dim})" for size in sizes), str(dim)])

    # Each loop has half of the scratchpad for a and b, or all of it if a starts in the first half and b ends in the
    # second. A program that sets the rows itself (LOOP_WS_CONFIG_SPAD_AB) has to leave enough of them.
    inputs = (f"({rows('m', 'k')} + {rows('n', 'k')}) * (LOOP_WS_CONFIG_SPAD_AB.b_end == 0)"
              " // (1 + (LOOP_WS.a_scratchpad == 1 and LOOP_WS.b_scratchpad == 2))")
    addresses = ["LOOP_WS_CONFIG_BOUNDS", "LOOP_WS_CONFIG_ADDRS_AB", "LOOP_WS_CONFIG_ADDRS_DC",
                 "LOOP_WS_CONFIG_STRIDES_AB", "LOOP_WS_CONFIG_STRIDES_DC", "LOOP_WS"]
    convolution = {"unit": "mesh", "instructions": [*(f"LOOP_CONV_WS_CONFIG_{i}" for i in range(1, 7)), "LOOP_CONV_WS"],
                   "results": ["y"], "csr_reads": ["mesh_settings", "store_settings"], "csrs": WEIGHT_STATIONARY,
                   # The loop configures its own loads, and its stores when it pools.
                   "csr_writes": {"load_settings": None, "store_settings": None},
                   "formats": [{"x": "int8", "w": "int8", "bias": "int32", "y": "int8"}]}
    image = ["batch", "row * stride + kernel_row * dilation", "column * stride + kernel_column * dilation"]
    result = {"bias": ["out"], "y": ["batch", "row", "column", "out"]}
    return {
        "loop_matmul": {
            **MATMUL, "init": "d", "operands": {**MATMUL["operands"], "d": ["m", "n"]}, "instructions": addresses,
            "optional": ["LOOP_WS_CONFIG_SPAD_AB"],
            "fields": {"LOOP_WS.residual_add": 0, **straight, **bounds("m", "n", "k"), **{
                f"LOOP_WS_CONFIG_ADDRS_{pair}.{name.lower()}_address": name.lower()
                for pair in ("AB", "DC") for name in pair},
                "LOOP_WS_CONFIG_STRIDES_AB.a_stride": "a.pitch", "LOOP_WS_CONFIG_STRIDES_AB.b_stride": "b.pitch"},
            "limits": {"LOOP_SCRATCHPAD_ROWS": [inputs], "LOOP_ACCUMULATOR_ROWS": [rows("m", "n")]},
            "storage": {name: ["host"] for name in "abcd"}, "csr_reads": [*MESH_READS, *streams, "store_settings"],
            "csrs": {**WEIGHT_STATIONARY, "store_settings.host_stride_bytes": "c.pitch",
                     **{f"load_settings[{i}].host_stride_bytes": f"{name}.pitch" for i, name in enumerate("abd")}},
            "formats": [{"a": "int8", "b": "int8", "d": bias, "c": result,
                         "fields": {"LOOP_WS.low_d": int(bias == "int8"), "LOOP_WS.full_c": int(result == "int32"),
                                    "LOOP_WS_CONFIG_STRIDES_DC.d_stride": f"d.pitch / {width[bias]}",
                                    "LOOP_WS_CONFIG_STRIDES_DC.c_stride": f"c.pitch / {width[result]}"}}
                        for bias in ("int32", "int8") for result in ("int8", "int32")]},
        "loop_residual_add": {
            "steps": ["add", "mul", "quantize"], "unit": "load", "instructions": addresses,
            "fields": {"LOOP_WS.residual_add": 1, "LOOP_WS.full_c": 0, "LOOP_WS.low_d": 0, **straight,
                       **bounds("row", "column", None),
                       "LOOP_WS_CONFIG_ADDRS_AB.a_address": "a", "LOOP_WS_CONFIG_ADDRS_AB.b_address": "b",
                       "LOOP_WS_CONFIG_ADDRS_DC.c_address": "y", "LOOP_WS_CONFIG_ADDRS_DC.d_address": 0,
                       "LOOP_WS_CONFIG_STRIDES_AB.a_stride": "a.pitch", "LOOP_WS_CONFIG_STRIDES_AB.b_stride": "b.pitch",
                       "LOOP_WS_CONFIG_STRIDES_DC.c_stride": "y.pitch", "LOOP_WS_CONFIG_STRIDES_DC.d_stride": 0},
            "operands": {"a": TILE, "b": TILE, "scale": [], "y": TILE}, "results": ["y"],
            "limits": {"LOOP_ACCUMULATOR_ROWS": [rows("row", "column")]},
            "storage": {**{name: ["host"] for name in "aby"}, "scale": [f"store_settings.{SCALE}"]}, "csr_reads": [*MESH_READS, *streams[:2], "store_settings"],
            "csrs": {**WEIGHT_STATIONARY, "store_settings.host_stride_bytes": "y.pitch", f"store_settings.{SCALE}": "scale",
                     **{f"load_settings[{i}].{name}": value for i, operand in enumerate("ab") for name, value in (
                         ("shrink", 1), ("block_stride", dim), ("host_stride_bytes", f"{operand}.pitch"),
                         ("scale_bits", IDENTITY_SCALE))}},
            "formats": [{"a": "int8", "b": "int8", "scale": "fp32", "y": "int8"}],
            "note": "The load streams can also scale each input, which then rounds before the sum."},
        "loop_convolution": {
            "kind": "conv_2d_nhwc_hwcf", **convolution, "init": "bias", "fields": {"LOOP_CONV_WS.depthwise": 0},
            "operands": {"x": [*image, "in"], "w": ["kernel_row", "kernel_column", "in", "out"], **result}},
        "loop_depthwise_convolution": {
            "kind": "depthwise_conv_2d_nhwc_hwc", **convolution, "init": "bias", "fields": {"LOOP_CONV_WS.depthwise": 1},
            "operands": {"x": [*image, "out"], "w": ["kernel_row", "kernel_column", "out"], **result}},
    }


def operations(dim):
    streams = (("MVIN", 0, ""), ("MVIN2", 1, "_2"), ("MVIN3", 2, "_3"))
    return {**tile_matmuls(dim), **{name: row for stream in streams for name, row in loads(*stream, dim).items()},
            **stores(dim), **loops(dim)}

# endregion
