# How an equation becomes a dispatch candidate

A matrix product can run on Gemmini when its indexing, arithmetic and observable results agree with a declared mapping. The source gives the recurrence and uses. [`nums.py`](../examples/designs/gemmini/spec/nums.py) defines arithmetic and widths. [`sw.py`](../examples/designs/gemmini/spec/sw.py) binds them to instructions.

## From one multiply to the full reduction

For signed bytes `a` and `b` and partial sum `p`, compare the low 20 bits.

```text
(((p + a*b + 2^19) & (2^20 − 1)) − 2^19) mod 2^20
= (p + a*b) mod 2^20
```

The [normalizer](../src/merlin/contracts/numerics/equivalence.py) collects polynomial coefficients modulo the result width. Both `p + a*b` and `p + a*(b+1) − a` leave one `p` and one `ab`. Replacing `b` with `a` leaves `a²` and fails. Zero-extending byte `0xff` produces 255 where sign extension gives −1. Unsupported operations and poison-producing overflow assumptions also block this proof.

For `C[i,j] = Σₖ A[i,k] B[k,j]` with a zero initializer, the [range check](../src/merlin/contracts/numerics/arithmetic.py) connects modular arithmetic to exact integers.

| Scope | Bound | Consequence |
|---|---|---|
| Product | 128² | Covers both signed-byte endpoints. |
| 16-term panel | 16 × 128² = 262,144 | Every prefix fits signed 20 bits. |
| K-term reduction | K × 128² < 2³¹ | Every panel boundary fits signed 32 bits. |
| K = 131,072 | All inputs −128 yield 2³¹ | Refuse the exact signed result. |

Equal batch maps add the same index `t` to A, B and C. Apply the proof separately at each `t`. The [frontend](../src/merlin/compiler/frontend/ir.py) can follow identity maps and `yield x` to a signed extension. Broadcasting a singleton batch changes the map. Widened bytes, arbitrary i32 inputs and a byte output require distinct checks.

## From the readout to six equivalent programs

Let `F` round to binary32, `R` round to nearest integer with ties to even, `L` clamp below −128 and `U` clamp above 127.

```text
acc → F(acc) → F(F(acc) × s) → R → L → U → i8
                              └───┬───┘
                           six valid orders
```

Keep both binary32 rounding points and a finite scale and product. For the final three operations, monotonicity gives `R(max(x,l)) = max(R(x), R(l))` and the corresponding identity for `min`. Both endpoints are integers, so rounding fixes them. The bounds commute when `l ≤ h`. Swapping adjacent stages reaches all six orders.

The [readout matcher](../src/merlin/compiler/discovery/contraction.py) follows the actual SSA chain and rounds its interval endpoints. It requires the exact final interval, signed conversion, a hardware binding and single-use absorbed intermediates.

| Changed condition | Why it matters |
|---|---|
| `acc = 3`, `s = 0.5` | Ties-to-even gives 2. Floor gives 1. |
| `acc = −2`, `s = −1` | ReLU before scaling gives 0. ReLU after scaling gives 2. Reordering needs a nonnegative scale and a ReLU binding. |
| A second reader uses `acc` | Preserve the raw result. A standalone contraction may still qualify. |

## From dispatches to search

`concat_rows(A₁B, A₂B) = concat_rows(A₁, A₂)B` holds row by row for a shared immutable B. Equal-shape independent products can also gain a batch dimension. [Grouping](../src/merlin/compiler/discovery/residency.py) checks available values, effects and consumers. `constituent_roots` names the original products. Packing incurs host work. Keeping B resident needs a storage proof. [Measure both choices](dispatch-selection.md).

## How the same recurrence constrains TorchAO

With zero point zero, an A-bit activation has maximum magnitude `2^(A−1)`. A symmetric W-bit weight reaches `2^(W−1)−1`. On 16 lanes this bounds every prefix by 260,096 for W8A8 and 896 for W4A4. Both fit 20 bits. A narrower grid can still use byte storage and an eight-bit store. The binding determines scale sharing, calibration supplies the scales and workload evaluation measures quality.

[Grid bounds](../src/merlin/contracts/numerics/formats.py) · [Recipe](../src/merlin/contracts/numerics/recipes.py) · [Readout laws](../src/merlin/contracts/numerics/readout.py)

## Reproduce the ATen search

Use a fresh output in an environment with PyTorch and model2MLIR.

```sh
export MERLIN_DESIGN_SPEC="$PWD/examples/designs/gemmini/spec"
export ATEN_CPU_CAPABILITY=default
merlin design support "$MERLIN_DESIGN_SPEC" --out out/gemmini-math
python -m pytest -q out/gemmini-math/tests/test_support.py
```

The [registry screen](../src/merlin/testgen/support/registry.py) filters installed functional schemas, checks shapes and dtypes on meta tensors, executes witnesses, exports them and lowers through model2MLIR. Inspect `program.mlir`, `candidates.json` (`regions[].derivation` and refusals) and `placement.json` for each [generated case](../src/merlin/testgen/support/generate.py).

Export failure, opaque semantics, numerical failure and partial coverage are distinct outcomes. A passing witness checks its inputs. The equation and bounds establish the admitted domain. Unsupported identities may need another matcher, such as the [padded convolution rule](equality-saturation.md).
