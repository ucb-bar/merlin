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

A command with a selector can use the same equations. The right operand of
these two in [MX-Gemmini](../../examples/designs/mx_gemmini/spec/isa.py) is a
scalar field. In [Atlas](../../examples/designs/atlas/spec/isa.py) it is another
register pair.

```python
class Vector:
    ADDS = out.write(src + immediate, "Add one BF16 scalar to every lane.")
    MULS = out.write(src * immediate, "Multiply every lane by one BF16 scalar.")

select_tile(op, VPU_OPS, Vector, numerics=nums.DIRECT)
```

```python
VADD_BF16 = dst.write(lhs + rhs, "Lane sum.")
VSUB_BF16 = dst.write(lhs - rhs, "Lane difference.")
VMUL_BF16 = dst.write(lhs * rhs, "Lane product.")
```

The enclosing command supplies the row range and guards. `select_tile`
matches by mnemonic and follows selector order. A missing equation leaves a
selector undescribed. A misspelled mnemonic or missing numerical rule is an
error. An equation that holds only for some values of another field takes
them as a condition, for example `when=row_length == 1`. A scalar on the
right of `+` or `*` addresses every lane. Check
[rounding and tables](share-lookup-tables.md#pinned-lookup-tables) separately.

## Instructions with a common operand layout

A description can cover a word whose behavior is already supplied by the
scalar core. [Atlas](../../examples/designs/atlas/spec/isa.py) lists all six
branches in decode order. The mnemonics must cover the full encoding.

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
