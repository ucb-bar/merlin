# Declare arithmetic

What happens when Gemmini adds one to 524,287? Inside the mesh the result wraps to −524,288. In the wider accumulator it becomes 524,288. To reproduce a result, Merlin needs to know where each operation runs and the width at that step.

## Integer steps

[Gemmini’s `nums.py`](../../examples/designs/gemmini/spec/nums.py) gives names to the three widths, then uses those names at the inputs and output of each equation.

```python
Element = Annotated[int, OPERAND_BITS]
Partial = Annotated[int, PARTIAL_SUM_BITS]
Accumulator = Annotated[int, ACCUMULATOR_BITS]
```

```python
@staticmethod
@equation
def mac(a: Element, b: Element, previous: Partial) -> Partial:
    return previous + a * b

@staticmethod
@equation
def accumulator_add(lhs: Accumulator, rhs: Accumulator) -> Accumulator:
    return lhs + rhs
```

Each multiply-add takes two 8-bit operands and returns a 20-bit partial sum. The separate accumulator adds at 32 bits. For a whole tensor update, an [indexed equation](../02-indexed-equations/README.md) makes the input indices and reduction axes explicit.

## Reading the result

A full-width store preserves the accumulator value. On the narrow path, Gemmini optionally applies ReLU, scales in binary32, rounds ties to even and clips to signed 8 bits. With unit scale and no activation, a sum of 130 becomes 127. The 20-bit wrap inside the mesh and this final clipping are separate operations.

The [instruction](declare-instructions.md#a-command) selects the readout. `numerics()` exports the arithmetic behind each choice, including `raw` and `scaled`. Format and packing rules belong alongside those equations so that [transfer sizes](declare-storage-transfers-and-timing.md#transfers) agree with the stored values.

## Floating formats and rounding

[Atlas](../../examples/designs/atlas/spec/nums.py) uses the same input and accumulator formats on two engines. They share this declaration.

```python
DOT = NarrowDot(operand=E4M3, accumulator=BF16, readout=FP32, max_code=0x7e, scale_bits=8,
                pack_exponents=(-6, 7))
```

| Engine | How it forms the sum |
| --- | --- |
| MXU0, `DOT.rounded_mac` | Each processing element rounds the running sum before passing it on. |
| MXU1, `DOT.anchored_sum` | The tree aligns products to a common exponent and adds them as integers, with a rounded seed. |

The same operands can therefore yield different answers. Even the input range matters. `max_code=0x7e` admits magnitudes through 448. The next code, `0x7f`, would multiply as 480 on MXU0.

## Pinned lookup tables

For a unary function such as the Atlas exponential, a [reference table](../../examples/designs/atlas/row-operations-and-result-tables.md) records one output word for each of the 65,536 BF16 inputs. `nums.py` names the digest of the raw words. `provenance/sources.json` identifies their source.

With `DESIGN` set to the design directory and `TABLES` to the directory of measured tables, Merlin verifies the digests before packaging the data.

```sh
merlin design import-numerics "$DESIGN/spec" "$TABLES" --bundle "$DESIGN/provenance/tables"
```

See [reduction order](../03-check-a-design-against-hardware/check-rounding-when-sums-are-split.md) for a way to test the result of splitting a sum across calls.

Next → [Declare elementwise mappings](declare-elementwise-mappings.md)
