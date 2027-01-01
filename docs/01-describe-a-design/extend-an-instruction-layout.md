# Extend an instruction layout

## Extending a layout

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/isa_encoding.py) starts from
the same `TileRegisters` interface. It uses the existing move-in and compute
layouts. The three chunk bits follow the DMA row count. They begin at
bit 52, 53, 54 or 55 on a 4, 8, 16 or 32 lane mesh, respectively.
The compute operand holds one tile, while DMA can move two.

```python
move_rows = (2 * cfg.dim).bit_length()
move_cols = max(cfg.dma.max_bytes, cfg.dim).bit_length()
side = cfg.dim.bit_length()
```

```python
self.base = layout.TileRegisters(
    host=whole("host_address"), move=TransferTile.fields(), mesh=MeshTile.fields(), absent=0xFFFFFFFF,
)

self.move_out = self.base.move_out.extend(
    rs2=packed(mx_chunk_id=3, reuse_tiled=1, offset=48 + move_rows),
)
# A flat program leaving these zero reuses tile (0, 0, 0)'s scales.
self.preload = self.base.preload.extend(
    rs1=(bits("preload_tile_k", 63, 55),),
    rs2=(bits("destination_tile_j", 47, 39), bits("destination_tile_i", 63, 55)),
)
```

The command list makes the extension visible. `base` is the tile
interface above. Only the store and preload need the added bits.

```python
self.MVIN2  = Command(1, base.move_in, rtl="LOAD2_CMD")
self.MVIN   = Command(2, base.move_in, rtl="LOAD_CMD")
self.MVOUT  = Command(3, self.tiles.move_out, rtl="STORE_CMD")
self.MVIN3  = Command(14, base.move_in, rtl="LOAD3_CMD")

self.COMPUTE_PRELOADED  = Command(4, base.compute, rtl="COMPUTE_AND_FLIP_CMD")
self.COMPUTE_ACCUMULATE = Command(5, base.compute, rtl="COMPUTE_AND_STAY_CMD")
self.PRELOAD            = Command(6, self.tiles.preload, rtl="PRELOAD_CMD")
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
    9, port="bounds", description="Set matrix tile counts and padding.",
    rs1=layout.prefixed("pad", counts), rs2=layout.prefixed("max", counts),
)
```

MX keeps the counts unprefixed. Its launch fills two spare bits below
the scratchpad row. Bit 10 enables tile reuse. Bit 12 selects one
lookup table per K block.

```python
launch = SourceRegisters(
    rs1=self.options + halves,
    rs2=(*self.control, bits("c_spad_row", 63, 32, maximum=scratchpad_rows - 1)),
)
self.LOOP_WS = Command(
    8, launch.extend(rs2=(bits("reuse_tiled", 10), bits("lut_per_k_block", 12))),
    description="Launch the configured weight-stationary loop.",
)
self.LOOP_WS_CONFIG_BOUNDS = Command(
    9, port="bounds", description="Set matrix tile counts and padding.",
    rs1=layout.prefixed("pad", self.counts), rs2=self.counts,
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
