# Number formats and virtual tiles

[nums.py](spec/nums.py) declares three operand formats. Each shares one E8M0 scale byte per block of 32 elements. Results accumulate in BF16.

| Format | Stored as |
|---|---|
| FP8 E4M3 | One byte per value |
| FP6 E3M2 | Four-bit indices into a codebook, two per byte. A codebook has 16 entries of six bits and occupies 12 bytes |
| FP4 E2M1 | Four bits per value, two per byte |

Activations pack along logical rows and weights along logical columns. The selected configuration uses FP8. The other two are described beside it.

```sh
merlin design quant-formats examples/designs/mx_gemmini/spec
```

## The three virtual tiles

`merlin oot new` writes one virtual tile per format. Each covers one scale block.

| Tile | Result | Operand layout |
|---|---|---|
| FP8 | 16×16 BF16 | E4M3FN codes. The scale bytes sit in the last activation column and the last weight row |
| FP4 | 32×32 BF16 | 512 data bytes, then 32 scale bytes |
| FP6 | 32×32 BF16 | 512 data bytes, then 32 scale bytes, and 16 codebooks of 12 bytes per operand |

## A virtual tile is not a native projection

The two lay out FP6 codebooks differently.

| | Activation codebooks | Bytes for 32 rows |
|---|---|---|
| Virtual tile | One per pair of rows, 16 in all | 192 |
| Native projection | One for the whole tensor, repeated every 16 rows | 24 |

A native projection fits the weight codebooks per 16 columns. Encode each layout separately. An index stream read with another codebook gives other values. The compiler chooses the tiling and which buffers to reuse.

## How a reduction rounds

Each of the two 16-lane reductions truncates the products, rounds per lane, scales the partial of its window and adds the partials in BF16. A product above 448 saturates to 448 in every format.

The reference accepts finite operands and finite lane values, combined scales in the normal exponent range, and partials and outputs that are zero or normal BF16 numbers. Direct FP6, other scale encodings and an accumulator seed that spans several blocks have semantics of their own, which the tiles do not cover.

The [RTL and numerical validation notebook](../../tutorials/02a-rtl-and-numerical-validation.ipynb) and the [dispatch and native validation notebook](../../tutorials/02b-dispatch-and-native-validation.ipynb) check packed cases and the reuse of FP8 weights on Verilator against references computed on the host.
