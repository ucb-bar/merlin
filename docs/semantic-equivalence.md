# How an equation becomes a dispatch candidate

Consider one output element of a Gemmini matrix product. Which facts let Merlin replace its entire PyTorch producer with a dispatch? The derivation has three inputs. The source program supplies the operations, index maps and uses. The numerical spec supplies the target's scalar functions and widths. The software spec binds those functions and storage to instructions. A PyTorch name alone supplies none of those proofs. See the [numerical spec](../examples/designs/gemmini/spec/nums.py) and [software mapping](../examples/designs/gemmini/spec/sw.py).

## From one multiply to the full reduction

Write the left byte as `a`, the right byte as `b`, and the partial sum as `p`. In the 20-bit result ring the Gemmini MAC expression is

```text
(((p + a*b + 2^19) & (2^20 - 1)) - 2^19) mod 2^20
= (p + a*b + 2^19 - 2^19) mod 2^20
= (p + a*b) mod 2^20.
```

The mask preserves the low 20 bits. Merlin expands sums and products, sorts the variables in each monomial, and adds coefficients modulo the result width. Both sides leave coefficient 1 for the monomial `ab` and coefficient 1 for `p`. The same coefficient comparison checks the full-width accumulator addition, the raw readout, and the source reduction body. For example, a source body written as `acc + a*(b+1) - a` reduces to `acc + a*b`. A body that uses `a*a` leaves a different monomial. Signed extension matters because a stored byte of 255 represents −1 when sign-extended and 255 when zero-extended. Arithmetic with unsupported operations or poison-producing overflow annotations cannot establish the source identity through this rule. [Normalizer](../src/merlin/contracts/numerics/equivalence.py) · [Source scalar extraction](../src/merlin/compiler/frontend/ir.py) · [Target arithmetic and range check](../src/merlin/contracts/numerics/arithmetic.py)

The index maps give the statement that has to hold for every output coordinate.

```text
C[i,j] = Σₖ A[i,k] B[k,j],     C initially zero.
```

Every product has absolute value at most `128^2`. Every prefix of a 16-element panel has magnitude at most 262,144, inside the signed 20-bit range. Across `K` terms, the current sufficient guard requires `K·128^2 < 2^31`. The modular recurrences therefore agree with the exact integer recurrence, including at each panel boundary. For `K=131072`, filling both operands with −128 gives a positive sum of `2^31`. The compiler declines the bounded-exact claim. This bound holds over the entire declared operand domain.

For equal batches, fix an arbitrary batch index `t`. The source maps select `A[t,i,k]`, `B[t,k,j]`, and `C[t,i,j]`. The same proof applies independently for each `t`. An intermediate tensor with scalar body `yield x` and identity input and output maps preserves `x[t,i,k]` at every coordinate. The frontend can follow this identity to expose a signed extension. A singleton batch expansion maps multiple coordinates to the same input and needs its own treatment. Explicitly widened signed-byte inputs, arbitrary i32 inputs, and a PyTorch call returning bytes have distinct contracts.

## From the readout to six equivalent programs

Let `F` round to binary32, `R` round to nearest integer with ties to even, `L(x) = max(x, −128)`, and `U(x) = min(x, 127)`. For a finite binary32 scale `s`, the current scaled byte exit computes

```text
x = F(F(acc) * s)
Qₛ(acc) = U(L(R(x))).
```

Both binary32 rounding points stay in the expression. Fusion never reassociates the floating multiply with the integer reduction. Three exact identities suffice after the multiply.

1. `R(max(x,l)) = max(R(x), R(l))` because `R` is monotone.
2. `R(min(x,h)) = min(R(x), R(h))` for the same reason.
3. `min(max(x,l),h) = max(min(x,h),l)` whenever `l ≤ h`.

Here both endpoints are integers fixed by `R`. The compiler can move rounding through either bound, and can swap the bounds. Starting from the declared exit, repeatedly applying these adjacent swaps reaches all six permutations of the three stages. The witness generator traverses that closure. The matcher independently composes the actual SSA operations, tracking the clamp interval and rounding its endpoints when rounding is encountered. A scale and intermediate products in the finite domain, an exact final interval, a signed-byte conversion, a bound hardware exit and elimination of only single-use intermediates are required. Each generated case contains the source stages and the recovered interval. [Readout identities](../src/merlin/contracts/numerics/readout.py) · [Fusion analysis](../src/merlin/compiler/discovery/contraction.py)

For example, with `acc=3` and `s=0.5`, the product is 1.5 and the fused byte is 2. Substituting floor gives 1. Returning the raw accumulator alongside the byte also changes the observable interface. In either case an independent raw contraction may still qualify. A ReLU before the exit can move after it if `s ≥ 0`, because `Q_s` is then nondecreasing and fixes zero. At `acc=-2, s=-1`, doing ReLU first gives 0 and doing it last gives 2. A hardware ReLU binding is separately required.

## From dispatches to search

Two products with a shared immutable RHS admit the row identity `concat_rows(A₁B, A₂B) = concat_rows(A₁, A₂)B`. Taking any output row proves the identity. Independent equal-shape products similarly admit an added batch coordinate. Merlin also checks SSA availability, intervening effects, observable consumers and the physical storage or packing required by the particular alternative. A retained RHS is a storage fact supplied by the target. Packing rows is an algebraic option with host pack/unpack work. In a grouped record, `constituent_roots` identifies the individual products used by the identity. Legality admits a candidate to the search. Its execution time depends on the backend and the workload. [Grouping implementation](../src/merlin/compiler/discovery/residency.py) · [Selection and measurement](dispatch-selection.md)

## How the same recurrence constrains TorchAO

A signed logical activation grid of width A with zero point zero has maximum magnitude `2^(A−1)`. Symmetric weight quantization with width W uses magnitudes up to `2^(W−1)−1`. Given a proven dot and suitable storage, multiplying these maxima by the panel length bounds every panel prefix. With Gemmini’s 16 lanes, W8A8 gives `16 × 128 × 127 = 260096`, which fits signed 20 bits. W4A4 gives `16 × 8 × 7 = 896`. A narrower logical grid can use byte storage. It does not imply a packed four-bit instruction or a four-bit saturating store. The scale-field binding determines how many columns may share a scale. Calibration supplies the actual scales and workload evaluation measures quality. Neither an observer choice nor the fastest recipe follows from arithmetic alone. [Grid derivation](../src/merlin/contracts/numerics/formats.py) · [TorchAO recipe construction](../src/merlin/contracts/numerics/readout.py)

## Reproduce the ATen search

In a Merlin environment with the matching model2MLIR checkout and PyTorch, run from the Merlin repository with a fresh output directory.

```sh
export MERLIN_DESIGN_SPEC="$PWD/examples/designs/gemmini/spec"
python -m merlin.cli design support "$MERLIN_DESIGN_SPEC" --out out/gemmini-math
python -m pytest -q out/gemmini-math/tests/test_support.py
```

Open `out/gemmini-math/README.md`. Follow a case into `program.pt2` for the exported PyTorch program, `program.mlir` for the frontend semantics, `candidates.json` for `regions[].derivation` and refusal reasons, and `placement.json` for the operations each candidate covers. The registry search filters installed functional call schemas, screens candidate shapes and result dtypes on meta tensors, executes the surviving calls, exports them, and lowers through model2MLIR. Numerical execution against an independent reference checks the sampled program. For each admitted contraction, the equation and range analysis justify the replacement throughout the stated domain. [Registry screen and PyTorch witness](../src/merlin/testgen/support/registry.py) · [Generation and verification](../src/merlin/testgen/support/generate.py)

The automatic search currently explores signed-byte matrix contractions, optional explicit widening, matrix and equal-batch geometries, and representable readout/control combinations. A call can fail export, retain opaque semantics, produce different numerical results, or yield only a partially covered graph. Those outcomes carry different evidence. Other valid identities may fall outside the scalar normalizer, affine-map recognizer, or registry search domain. The separate padded-dot experiment now recognizes a static signed-byte convolution through its zero padding, index maps and reduction. [Equality saturation and Lean replay](equality-saturation.md) The spec author need not add an ATen name or a list of readout permutations to enable this search.
