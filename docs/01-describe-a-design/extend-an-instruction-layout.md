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
base = TileRegisters(host=whole("host_address"), move=move, mesh=mesh, absent=0xFFFFFFFF)

self.move_in = base.move_in
self.compute = base.compute
self.move_out = base.move_out.extend(
    rs2=packed(mx_chunk_id=3, reuse_tiled=1, offset=48 + move_rows),
)
# A flat program leaving these zero reuses tile (0, 0, 0)'s scales.
self.preload = base.preload.extend(
    rs1=(bits("preload_tile_k", 63, 55),),
    rs2=(bits("destination_tile_j", 47, 39), bits("destination_tile_i", 63, 55)),
)
```

Each design supplies its own geometry. The extension preserves the original
fields. A repeated name or bit collision fails when the layout is assembled.
Within one spec, a `BitLayout` subclass can add fields to an existing layout.
Inherited field names and bit positions remain reserved.

## Extending a launch

The two matrix loops use the same three halfwords for the tile counts.
Gemmini names each bound with a `max_` prefix. Padding occupies the
corresponding halfword of the other source register.

```python
counts = halfwords("i", "j", "k")
bounds = SourceRegisters(rs1=prefixed("pad", counts), rs2=prefixed("max", counts))
```

MX uses the unprefixed counts. The launch adds two controls in the
unused bits below the **scratchpad** row.

```python
counts = halfwords("i", "j", "k")
bounds = SourceRegisters(rs1=prefixed("pad", counts), rs2=counts)
```

```python
launch = SourceRegisters(
    rs1=self.options + halves,
    rs2=(*self.control, bits("c_spad_row", 63, 32, maximum=scratchpad_rows - 1)),
)
self.launch = launch.extend(rs2=(bits("reuse_tiled", 10), bits("lut_per_k_block", 12)))
```

Follow those controls through the [matrix sequencer](bind-scale-transfers.md).

Next → [Reuse vector encodings](reuse-vector-encodings.md)
