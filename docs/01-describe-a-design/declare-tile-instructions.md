# Declare tile instructions

## A tile equation

[Atlas](../../examples/designs/atlas/spec/isa.py) uses a pair of registers for
a BF16 tile and one for a packed tile. Both conversions read a **retained scale**.

```python
VFP8PACK   = packed_dst.write(lanes("fp8_pack", src, scale), "Scale and pack BF16 to FP8.")
VFP8UNPACK = dst.write(lanes("fp8_unpack", packed_src, scale), "Widen and scale FP8.")
```

Bind the table with `self.tile_equations`. The binding checks the register
order, the encoded operands used by retained settings and the numerical
rule for each operation. A bitwise copy needs no rounding rule.

## One equation per operation

[Atlas](../../examples/designs/atlas/spec/isa.py) gives each operation a
separate opcode. Its two inputs are register pairs.

```python
VADD_BF16 = dst.write(lhs + rhs, "Lane sum.")
VSUB_BF16 = dst.write(lhs - rhs, "Lane difference.")
VMUL_BF16 = dst.write(lhs * rhs, "Lane product.")
```

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/isa.py) selects the
operation inside `VPU_EXEC`. The operand on the right distinguishes a
second scratchpad read from a BF16 immediate.

```python
ADD  = out.write(a + b)
SUB  = out.write(a - b)
MUL  = out.write(a * b)
MAX  = out.write(lanes("maximum", a, b))
ADDS = out.write(a + immediate)
MULS = out.write(a * immediate)
```

```python
selected = operands.select_tile(op, isa_encoding.VPU_OPS, Vector, numerics=nums.DIRECT)
if selected.reads(b):
    assume(operands.forward_rows(src2, dst, rows, capacity=spad.rows))
```

Only a two-source equation has to protect unread rows of `b`.
`select_tile` follows the encoded selector order. An unknown name or
missing numerical rule is an error. An omitted selector remains
undescribed. A compiler mapping for an immediate must identify the
selector, immediate and row count. It cannot select a two-source add.

The same equation can round differently. Add 1 and 3/512. Atlas truncates
the BF16 result to `0x3f80`. MX rounds to nearest even and returns
`0x3f81`. Check [rounding and tables](share-lookup-tables.md#pinned-lookup-tables)
for each implementation.

## A fused operation

[MX arithmetic](../../examples/designs/mx_gemmini/spec/nums.py) rounds the
difference to BF16 before indexing the exponential table.

```python
EXP_SUB = LaneSequence("subtract", then="exp")
```

`EXPSUM` adds a second result. It sums adjacent lanes in an FP32 tree,
accumulates rows in order and rounds once per complete group. A partial
group still produces the exponentials. Both fused operations have numerical
references. Command replay would also need the optional units and the
routing of the second result.

## Instructions with a common operand layout

For branches the scalar core supplies the behavior.
[Atlas](../../examples/designs/atlas/spec/isa.py) names every encoding
in decode order.

```python
self.family(
    encoding.branch,
    BEQ="Branch if equal.",     BNE="Branch if unequal.",
    BLT="Signed less than.",    BGE="Signed greater than or equal.",
    BLTU="Unsigned less than.", BGEU="Unsigned greater than or equal.",
)
```

## Legal and described programs

An `assert` states a hardware rule. Gemmini cannot complete a widening
load from the special zero address.

```python
context = destination.setting
widens = destination.is_accumulator and context.shrink
assert not (widens and host.address == 0), (
    "a load of zeros reports more bytes than a widening load waits for"
)
```

An `assume` states the scope of the description. Gemmini's load
configuration leaves other combinations of repetition, scale and
widening unspecified.

```python
assume(pixel_repeats <= 1 and (scale_bits == IDENTITY_SCALE or not shrink))
```

Next → [Declare a sequencer](declare-a-sequencer.md)
