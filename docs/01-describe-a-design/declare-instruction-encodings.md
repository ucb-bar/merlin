# Declare instruction encodings

Keep the **register layout** and selectors in `isa_encoding.py`. Put the effects in `isa.py`.

## Commands

[Gemmini](../../examples/designs/gemmini/spec/isa_encoding.py) builds a tile interface
from the host, move and mesh layouts. Each command names a function code, a
register layout and an optional RTL alias.

```python
base = TileRegisters(host=whole("host_address"), move=move, mesh=mesh, absent=0xFFFFFFFF)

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

The fields of a local address read from low to high. `Bits(high, low)`
includes both ends. `Bit(index)` declares a flag. The layout rejects overlap.

```python
class LocalAddress(BitLayout):
    row            = Bits(ROW_BITS - 1, 0)
    garbage        = Bit(ROW_BITS)
    norm_command   = Bits(28, 26)
    read_full      = Bit(29)
    accumulate     = Bit(30)
    is_accumulator = Bit(31)

address = LocalAddress.fields()
rows = OperandField("rows", offset=48, width=COUNT_BITS, maximum=cfg.mesh_dim)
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
        OperandField("pixel_repeats", offset=8, width=COUNT_BITS),
        OperandField("block_stride", offset=16, width=ROW_BITS),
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
base = TileRegisters(host=whole("host_address"), move=move, mesh=mesh, absent=0xFFFFFFFF)
```

Only the complete low 32-bit sentinel permits nonzero padding in that
address. The row and column counts still use their ordinary rules.

See [a design with one transfer](example-design-with-one-transfer.md#isa_encodingpy) for a complete example using `RV32I.custom` and `select`.

Next → [Extend an instruction layout](extend-an-instruction-layout.md)
