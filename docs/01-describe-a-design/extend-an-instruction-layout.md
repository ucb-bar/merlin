# Extend an instruction layout

## Extending a layout

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/isa_encoding.py) declares
the same address and tiles. Its fields grow with the selected mesh, so a function
of the configuration returns the encoding. The compute operand holds one tile,
while DMA can move two.

```python
side = cfg.dim.bit_length()
move_rows = (2 * cfg.dim).bit_length()
move_columns = max(cfg.dma.max_bytes, cfg.dim).bit_length()
```

PRELOAD has free bits above the tile. MX stores the scale indices there. A
subclass adds them to the operand.

```python
class Weights(MeshTile):
    tile_k = bits(63, 55)

class Result(MeshTile):
    tile_j = bits(47, 39)
    tile_i = bits(63, 55)
```

The three chunk bits of a store follow the DMA row count. They begin at
bit 52, 53, 54 or 55 on a 4, 8, 16 or 32 lane mesh, respectively. `extend`
adds fields that keep their own names.

```python
MoveIn  = registers(host_address=whole, destination=TransferTile)
MoveOut = registers(host_address=whole, source=TransferTile).extend(
    rs2=packed(mx_chunk_id=3, reuse_tiled=1, offset=48 + move_rows),
)
Compute = registers(a=MeshTile, b=MeshTile)
```

The command list makes the extension visible.

```python
MVIN2 = Command(1, MoveIn, rtl="LOAD2_CMD")
MVIN  = Command(2, MoveIn, rtl="LOAD_CMD")
MVOUT = Command(3, MoveOut, rtl="STORE_CMD")
MVIN3 = Command(14, MoveIn, rtl="LOAD3_CMD")

COMPUTE_PRELOADED  = Command(4, Compute, rtl="COMPUTE_AND_FLIP_CMD")
COMPUTE_ACCUMULATE = Command(5, Compute, rtl="COMPUTE_AND_STAY_CMD")
PRELOAD            = Command(6, registers(preload=Weights, destination=Result), rtl="PRELOAD_CMD")
```

Each design supplies its own geometry. The extension preserves the original
fields. A repeated name or bit collision fails when the layout is assembled.

## Extending a launch

The two matrix loops use the same three halfwords for the tile counts.
Each loop starts with `counts = packed(i=16, j=16, k=16)`. The padding
halfwords in `rs1` follow the same order as the counts in `rs2`.
Gemmini names its upper bounds with a `max_` prefix.

```python
LOOP_WS_CONFIG_BOUNDS = Command(
    9, registers(pad=counts, max=counts), port="bounds", description="Set matrix tile counts and padding.",
)
```

MX keeps the counts unprefixed. Its launch fills two spare bits below
the scratchpad row. Bit 10 enables tile reuse. Bit 12 selects one
lookup table per K block.

```python
half = bits(width=2, maximum=2)
options = (*packed(accumulate=1, full_c=1, low_d=1), bits("activation", 10, 8, fixed=NO_ACTIVATION))
control = (
    *packed(transpose_a=1, transpose_b=1, resadd=1), SKIP.field,
    *packed(inc_acc_address=1, spad_only=1, reuse_tiled=1, offset=8), bits("lut_per_k_block", 12),
)
counts = packed(i=16, j=16, k=16)

LOOP_WS = Command(
    8, description="Launch the configured weight-stationary loop.",
    rs1=options + packed(b_half=half, a_half=half, offset=16),
    rs2=(*control, bits("c_spad_row", 63, 32, maximum=cfg.scratchpad.rows - 1)),
)
LOOP_WS_CONFIG_BOUNDS = Command(
    9, registers(pad=counts).extend(rs2=counts), port="bounds",
    description="Set matrix tile counts and padding.",
)
```

## A stable field name

The six convolution setup words have identical field positions and
widths. Existing MX exports use shorter names for 16 of the 40 fields.
The `exported` argument preserves those spellings for recorded commands.
Both software interfaces can read `tile.kernel_dim`.

```python
LOOP_CONV_WS_CONFIG_2 = Command(
    17, port="tile", description="Set pooling, kernel and output tile extents.",
    rs1=packed(pool_padding=8, pool_stride=8, pool_size=16, pool_output_columns=16, kernel_dim=16),
    rs2=packed(channels=16, columns=16, rows=16, batches=16),
    exported={"kernel_dim": "kernel_size"},
)
```

Follow those controls through the [matrix sequencer](bind-scale-transfers.md).

Next → [Reuse vector encodings](reuse-vector-encodings.md)
