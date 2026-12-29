"""Archived controller equations for regression tests against RTL iterators."""

STORE = "CONFIG_CMD.store"
STRIDE = f"{STORE}.host_stride_bytes"
PLAIN = f"{STORE}.pool_stride == 0 and {STORE}.pool_size == 0"
FULL = "source_is_accumulator and source_read_full"


def wrapped(count, bits):
    """A zero terminal count on a wrapping counter means one full period."""
    period = 1 << bits
    return f"({count} + {period - 1}) % {period} + 1"


def pooled_axis(axis, padding):
    """Only windows ending on a real pixel can write a full accumulator word."""
    size = wrapped(f"{STORE}.pool_out_{axis}", 8)
    last = f"({STORE}.pool_size - 1) % 4 - {STORE}.{padding}_padding"
    first = f"max(0, -(({last}) // {STORE}.pool_stride))"
    stop = f"min({size}, -(({last} - {STORE}.out_{axis}) // {STORE}.pool_stride))"
    return size, first, f"{stop} - {first}"


def store_regions():
    """StoreController.scala uses different counters for ordinary, flat and pooled writes."""
    rows, top, height = pooled_axis("rows", "upper")
    columns, left, width = pooled_axis("columns", "left")
    pitch = f"{STORE}.pool_out_dim * {STRIDE}"
    pixels = f"{STORE}.out_rows * {STORE}.out_columns"
    channels = "min(source_columns + sw.mesh_dim * (source_columns == 0), sw.mesh_dim)"
    pooled = f"{STORE}.pool_stride != 0"
    return [
        dict(name="one-dimensional", when=f"{STORE}.pool_stride == 0 and {STORE}.pool_size != 0",
             requires=f"source_columns > 0 and source_columns <= sw.mesh_dim and {pixels} > 0 and {pixels} <= 1 << 12",
             repeat=[[f"{STORE}.out_rows", pitch]], rows=f"{STORE}.out_columns",
             row_bytes="source_columns * element_bytes"),
        dict(name="pooled", when=pooled, element_bytes=[dict(format="operand")],
             repeat=[[rows, pitch]], rows=columns, row_bytes=f"{channels} * element_bytes"),
        dict(name="pooled, full-width pixels", when=f"{pooled} and {FULL}",
             address=f"host_address + ({top} * {STORE}.pool_out_dim + {left}) * {STRIDE}",
             repeat=[[height, pitch]], rows=width, row_bytes=f"{channels} * bytes.accumulator"),
    ]


# Both loop controllers count transfers in whole mesh blocks.
BLOCKS = dict(block_len="max(config.DMA_MAX_BYTES // (DIM * bytes.operand), 1)",
              block_len_acc="max(config.DMA_MAX_BYTES // (DIM * bytes.accumulator), 1)")


def ceil_div(count, step):
    return f"((({count}) + ({step}) - 1) // ({step}))"


def extend(commands):
    """Augment a fresh primitive binding without changing the compiler contract."""
    from . import convolution_loop, matrix_loop

    loops = {"LOOP_WS": matrix_loop, "LOOP_CONV_WS": convolution_loop}
    commands["hardware_loops"] = {name: loop.launch() for name, loop in loops.items()}
    commands["memory_reads"] = {name: loop.reads() for name, loop in loops.items()}
    writes = commands["memory_writes"]
    writes["STORE_CMD"]["regions"].extend(store_regions())
    writes.update({name: loop.writes() for name, loop in loops.items()})
    return commands
