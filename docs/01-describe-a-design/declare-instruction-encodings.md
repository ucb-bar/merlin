# Declare instruction encodings

Keep the **register layout** and selectors in `isa_encoding.py`. Put the effects in `isa.py`.

## Commands

[Gemmini](../../examples/designs/gemmini/spec/isa_encoding.py) builds a tile interface
from the host, move and mesh layouts. Each command names a function code, a
register layout and an optional RTL alias.

```python
base = layout.TileRegisters(host=whole("host_address"), move=move, mesh=mesh, absent=0xFFFFFFFF)

MVIN2      = Command(1, base.move_in, rtl="LOAD2_CMD")
MVIN       = Command(2, base.move_in, rtl="LOAD_CMD")
MVIN3      = Command(14, base.move_in, rtl="LOAD3_CMD")
MVOUT      = Command(3, base.move_out, rtl="STORE_CMD")
```

Both arrays use the same function codes for preload and the two compute operations.

```python
COMPUTE_PRELOADED  = Command(4, base.compute, rtl="COMPUTE_AND_FLIP_CMD")
COMPUTE_ACCUMULATE = Command(5, base.compute, rtl="COMPUTE_AND_STAY_CMD")
PRELOAD            = Command(6, base.preload, rtl="PRELOAD_CMD")
```

## Fields

Read the local address from low to high. The two ends of each bit range
are inclusive. A flag needs only its bit index.

```python
address = (
    bits("row", ROW_BITS - 1, 0), bits("garbage", ROW_BITS),
    bits("norm_command", 28, 26), bits("read_full", 29),
    bits("accumulate", 30), bits("is_accumulator", 31),
)
rows = layout.OperandField("rows", offset=48, width=COUNT_BITS, maximum=cfg.mesh_dim)
```

`maximum=cfg.mesh_dim` limits the tile height. A command can use a different
row or column width when it moves several tiles.

## One command with several layouts

Gemmini selects the `CONFIG` layout with the two low bits of rs1.
Each case has its own behavior in `isa.py`. Here is the load form
with selector value 1.

```python
selector = bits("config_type", 1, 0)
```

```python
load = SourceRegisters.selected(
    selector, 1,
    rs1=(
        bits("shrink", 2),
        bits("state", 4, 3, maximum=2),
        layout.OperandField("pixel_repeats", offset=8, width=COUNT_BITS),
        layout.OperandField("block_stride", offset=16, width=ROW_BITS),
        bits("scale_bits", 63, 32),
    ),
    rs2=whole("host_stride_bytes"),
)
```

## Bits nobody names

With `padding = Padding()`, unnamed bits are reserved as zero. Gemmini and
MX-Gemmini also accept an absent local address in either mesh operand.
The exception belongs to the mesh layout. It follows `compute` and
`preload` through extensions and leaves **transfer** descriptors unchanged.

```python
base = layout.TileRegisters(host=whole("host_address"), move=move, mesh=mesh, absent=0xFFFFFFFF)
```

Only the complete low 32-bit sentinel permits nonzero padding in that
address. The row and column counts still use their ordinary rules.

The [mesh operand check](../../examples/designs/gemmini/spec/isa.py) tests
only the row, memory selector and three tags. The row width follows the
configured memories. The normalization bits do not participate.

```python
LOCAL = LocalAddress.from_tiles(
    GemminiEncoding.Tiles.base, row="row", select="is_accumulator", tags=("garbage", "read_full", "accumulate"),
)
```

See [a design with one transfer](example-design-with-one-transfer.md#isa_encodingpy) for a complete example using `RV32I.custom` and `select`.

Next → [Extend an instruction layout](extend-an-instruction-layout.md)
