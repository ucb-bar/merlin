# Declare arithmetic

Use `nums.py` to state where a value rounds or wraps. For an instruction
that produces a **whole tensor**, write an [indexed equation](../02-indexed-equations/README.md).

## Integer steps

[Gemmini](../../examples/designs/gemmini/spec/nums.py) declares each signed
format once. The decorator lists the input ports in argument order. The
return expression shows where to wrap the result.

```python
Element     = Int(8)
Partial     = Int(20)
Accumulator = Int(32)

class GemminiMath(integer.SerialDot):
    """The mesh wraps each MAC. The accumulator adds sign-extended partial sums."""

    @equation(Element, Element, Partial)
    def mac(a: int, b: int, previous: int) -> int:
        return Partial(previous + a * b)

    @staticmethod
    def shifted_cell_output(value: int, shift: int, propagate: bool, previous_propagate: bool) -> int:
        """Only a change of the propagate selector shifts a departing partial sum."""
        departing = propagate != previous_propagate
        shifted = integer.shift_even(value, shift) if departing else value
        return integer.saturate(shifted, Partial.bits)

    @equation(Accumulator, Accumulator)
    def accumulator_add(lhs: int, rhs: int) -> int:
        return Accumulator(lhs + rhs)
```

The partial sum is 20 bits wide, so `GemminiMath.mac(1, 1, 524287)` gives
`-524288`. Adding two partial sums in the accumulator wraps at 32 bits.
The reduction lists full, scaled, shifted and requantized exits separately.

## Reading the result

A full-width store preserves the accumulator value. On the narrow path, Gemmini optionally applies ReLU, scales in binary32, rounds ties to even and clips to signed 8 bits. With unit scale and no activation, a sum of 130 becomes 127. The 20-bit wrap inside the mesh and this final clipping are separate operations.

The [instruction](declare-instructions.md#a-command) selects the readout. `numerics()` exports the arithmetic behind each choice, including `raw` and `scaled`. Format and packing rules belong alongside those equations so that [transfer sizes](declare-storage-transfers-and-timing.md#transfers) agree with the stored values.

## Active lanes

[RVV](../../examples/designs/rvv/spec/nums.py) selects a width for the active
strip. [Vortex](../../examples/designs/vortex/spec/nums.py) uses a fixed word
on every active thread. Each declaration generates arithmetic equations
and supplies the widths for the format table.

```python
class RvvMath(VectorMath):
    elements = (Int(8), Int(16), Int(32), Int(64))
    integer = Wrap(signed_minmax=True)
```

```python
WORDS = ThreadMath(word=Int(32), integer=Wrap())
```

[Muon](../../examples/designs/muon/spec/nums.py) uses the same declaration
as Vortex. `ThreadMath` wraps sums, differences and products at the word
width. RVV additionally requests signed extrema. The warp supplies the
number of active positions in each equation, independently of SIMD width.

Next → [Declare mixed precision](declare-mixed-precision.md)
