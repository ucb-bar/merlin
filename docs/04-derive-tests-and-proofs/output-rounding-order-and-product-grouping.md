# Output rounding order and product grouping

After this page you can tell when the steps from accumulator to output byte may be reordered, and when several products may run as one.

## Six orders of round and clamp

A scaled readout converts the accumulator to binary32, multiplies by a scale, rounds to an integer with ties to even and clamps to [−128, 127]. Programs write the last three steps in different orders, and all six give the same byte:

```text
acc → F(acc) → F(F(acc) × s) → R → L → U → i8
                              └───┬───┘
                           six valid orders
```

Rounding is monotonic and both bounds are integers, so `R(max(x, l)) = max(R(x), l)`, and likewise for `min`. The two clamps commute. Swapping neighbours reaches every order.

Nothing else moves:

| Changed condition | Why it matters |
|---|---|
| `acc = 3`, `s = 0.5` | Ties to even gives 2. Floor gives 1 |
| `acc = −2`, `s = −1` | ReLU before scaling gives 0, after scaling 2 |
| A second reader uses `acc` | The raw result must be preserved |

The [readout matcher](../../src/merlin/compiler/discovery/contraction.py) follows the actual chain of values in the program. [Equality saturation](find-equivalent-forms-by-equality-saturation.md) searches the six orders and writes a certificate.

## Several products as one

`concat_rows(A₁B, A₂B) = concat_rows(A₁, A₂)B` holds row by row when B is shared and unmodified. [Grouping](../../src/merlin/compiler/discovery/residency.py) checks that and names the original products in `constituent_roots`. It also proposes stacking columns under a shared left operand, and batching independent products of equal shape. Whether the grouped form is faster is a [measurement](../06-select-dispatches/README.md), because packing rows costs **host work**.

## Quantization

The range bound that admits a product also constrains the **quantization** grid. With zero point zero, 8-bit weights and activations bound every 16-term prefix by 260,096, and 4-bit ones by 896. Both fit the 20-bit partial sum ([grid bounds](../../src/merlin/contracts/numerics/formats.py)). Only a workload evaluation measures quality.

Next: [Find equivalent forms by equality saturation](find-equivalent-forms-by-equality-saturation.md)
