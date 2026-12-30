# Check a rewrite proof with Lean

After this page you can have Lean check the **proof** behind a rewrite.

Each rule of [equality saturation](find-equivalent-forms-by-equality-saturation.md) writes `Certificate.lean`. Its status is `emitted` until the Lean kernel has checked it, then `kernel_checked`.

## What a certificate says

The readout certificate models every finite binary32 value as an integer multiple of 2⁻¹⁴⁹:

```lean
def units : Int := 2^149

def roundEven (n : Int) : Int :=
  let q := n / units
  let r := n % units
  if 2*r < units ∨ (2*r = units ∧ q%2 = 0) then q*units else (q+1)*units

theorem roundEven_mono {x y : Int} (h : x ≤ y) : roundEven x ≤ roundEven y := by
```

From monotonic rounding and bounds that rounding leaves fixed, the six orders follow. A fractional bound breaks the second premise: at a lower bound of 1.5, zero becomes 2 when clamped first and 1 when rounded first.

The row certificate quantifies over the accumulator step, so it holds for per-step rounding too. The **convolution** certificate decodes the packed reduction index into channel, kernel row and kernel column.

The Python matcher and the projection of a program into Lean remain trusted.

## Run the kernel check

Use a checkout of [`opencompl/lean-mlir`](https://github.com/opencompl/lean-mlir) at commit `b8c4a771319a044854a4bbb49b8821381ef86ff8` with its `lean-toolchain`. Set `LEAN_MLIR` to the checkout and `LAKE` to its Lake executable.

```sh
(cd "$LEAN_MLIR/LeanMLIR" && "$LAKE" build LeanMLIR.Transforms.Rewrite.Rewrite)
merlin design eqsat examples/designs/gemmini/spec --rule readout \
  --lean-project "$LEAN_MLIR" --lake "$LAKE" --out out/readout-checked
```

The other two rules have drivers of their own, on the bundled Atlas and Gemmini designs:

```sh
python tests/integration/designs/atlas/row_packing.py out/atlas-row-packing \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
python tests/integration/designs/gemmini/replay/validation/eqsat_convolution.py out/conv \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

In [proof capsules](generate-tests-with-proofs.md), set `MERLIN_LEAN_PROJECT` and `MERLIN_LAKE` to repeat the check during replay.

Next: [Lower a program](../05-lower-a-program/README.md)
