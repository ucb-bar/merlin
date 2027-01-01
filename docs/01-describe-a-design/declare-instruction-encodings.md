# Declare instruction encodings

Keep the **register layout** and selectors in `isa_encoding.py`. Put the effects in `isa.py`.

## Commands

[Gemmini](../../examples/designs/gemmini/spec/isa_encoding.py) names a function
code, the operands and an optional RTL alias for each command.

```python
CONFIG = Command(0, Config, rtl="CONFIG_CMD")

MVIN2      = Command(1, MoveIn, rtl="LOAD2_CMD")
MVIN       = Command(2, MoveIn, rtl="LOAD_CMD")
MVIN3      = Command(14, MoveIn, rtl="LOAD3_CMD")
MVOUT      = Command(3, MoveOut, rtl="STORE_CMD")
```

Both arrays use the same function codes for preload and the two compute operations.

```python
COMPUTE_PRELOADED  = Command(4, Compute, rtl="COMPUTE_AND_FLIP_CMD")
COMPUTE_ACCUMULATE = Command(5, Compute, rtl="COMPUTE_AND_STAY_CMD")
PRELOAD            = Command(6, Preload, rtl="PRELOAD_CMD")
```

`registers` lists the operands in hardware order, rs1 and then rs2. Each name
prefixes the fields of its operand, as in `destination_row`. `whole` is an
operand that fills its register.

```python
MoveIn  = registers(host_address=whole, destination=TransferTile)
MoveOut = registers(host_address=whole, source=TransferTile)
Compute = registers(a=MeshTile, b=MeshTile)
Preload = registers(preload=MeshTile, destination=MeshTile)
```

## Fields

Read the local address from low to high. The two ends of each bit range
are inclusive. A flag needs only its bit index.

```python
class LocalAddress(BitLayout):
    row            = bits(0, width=ROW_BITS)
    garbage        = bits(ROW_BITS)
    norm_command   = bits(28, 26)
    read_full      = bits(29)
    accumulate     = bits(30)
    is_accumulator = bits(31)

    # The comparator ignores the normalization command.
    compare = row, garbage, read_full, accumulate, is_accumulator


class MeshTile(LocalAddress):
    columns = bits(32, width=COUNT_BITS, maximum=cfg.mesh_dim)
    rows    = bits(48, width=COUNT_BITS, maximum=cfg.mesh_dim)
    absent  = 0xFFFFFFFF


class TransferTile(LocalAddress):
    columns = bits(32, width=MOVE_COL_BITS)
    rows    = MeshTile.rows
```

With `width=`, the position is the low bit. The mesh dimensions start
at bits 32 and 48. Each can reach `cfg.mesh_dim`. A transfer may span more
columns. Use `fixed=` for a single legal value. MX requires
`bits("a_stride", 30, 16, fixed=1)` because the array always advances by
one row and the reservation station uses the encoded stride.

## One command with several layouts

Gemmini selects the `CONFIG` layout with the two low bits of rs1.
Each case has its own behavior in `isa.py`. Here is the load form
with selector value 1.

```python
selector = bits("config_type", 1, 0)
```

```python
load = SourceRegisters.selected(selector, 1,
    rs1=(
        bits("shrink", 2),
        bits("state", 4, 3, maximum=2),
        bits("pixel_repeats", 8, width=COUNT_BITS),
        bits("block_stride", 16, width=ROW_BITS),
        bits("scale_bits", 63, 32),
    ),
    rs2=whole("host_stride_bytes"),
)
```

## Bits nobody names

Unnamed bits are reserved as zero. A catalog lists the ones that the hardware
ignores with `padding = Padding(ignored_words=...)`. Gemmini and
MX-Gemmini also accept an absent local address in either mesh operand.
`absent` in `MeshTile` declares that value, so `Compute` and `Preload` accept
it and transfers do not.

Only the complete low 32-bit value permits nonzero padding in that
address. The row and column counts still use their ordinary rules.

The array tests only the fields in `compare`: the **row** first, then three
flags, and the **memory select** last. The [mesh operand check](../../examples/designs/gemmini/spec/isa.py)
uses the same list. The normalization bits do not participate.

```python
rocc = layout.word(ROCC_OPCODE, xlen=XLEN, local=MeshTile)
```

See [a design with one transfer](example-design-with-one-transfer.md#isa_encodingpy) for a complete example using `RV32I.custom` and `select`.

Next → [Extend an instruction layout](extend-an-instruction-layout.md)
