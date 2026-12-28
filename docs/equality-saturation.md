# Equality saturation and Lean replay

A rewrite can change how many products the compiler computes without changing a single output. Merlin groups equivalent expressions before physical scheduling. Each rewrite requires a specific arithmetic or indexing guard.

## Shared xDSL engine

The [indexed search](indexed-compute.md) and the readout search share
[one EqSat runtime](../src/merlin/compiler/semantic/egraph.py) using the
repository's pinned xDSL. `equivalence.graph` contains typed terms and
`equivalence.class` groups alternatives. The runtime uses
`EqsatPDLInterpFunctions` for class union and congruence repair, and its
`KnownOps` table for common subexpressions. Merlin supplies guarded Python
rewrites and controls the search budget. Running these rules requires no
external PDL compiler.

For example, a reduction can discover a widening multiply through an
identity view after the view and its source become one class. The alternative
must satisfy the same arithmetic and indexing guards as a direct multiply.
Changing the intermediate to byte arithmetic with wrap prevents this merge.
The [round-trip tests](../tests/unit/compiler/test_indexed_eqsat.py) show how
to load the graph with the `Indexed`, `Equivalence` and `Builtin` dialects.

## Readout certificates

Indexed proof edges are distinct from the Lean certificates described here.

```sh
spec=examples/designs/gemmini/spec
merlin design eqsat "$spec" --rule readout --out out/readout
```

Inspect `report.json`, `readout-0.mlir`, `fractional-bound.mlir` and `Certificate.lean`. `matched` means the source qualified. `emitted` means the proof file exists. Lean must check it separately.

```text
spec + prepared MLIR
          │
    match and check guards
          │
   ┌──────┴──────┐
   A ≡ B ≡ C     refusal with failed premise
   │       │
   │       └──→ project equations → replay in Lean
   └──────────→ materialize one form → check placement again
```

`merlin design candidates SPEC PROGRAM.mlir` reports direct `regions` and `partitions`, compatible `grouped_products`, guarded `rewrite_candidates` and `refusals`. For example, an unbound hardware exit can produce `no_readout_binding`. Candidate positions refer to that input. After rewriting, run [discovery](../src/merlin/compiler/discovery/) on the new SSA graph.

## Readout, row packing, and padded convolution

| Rule | Identity | Guard |
|---|---|---|
| [`readout`](../src/merlin/compiler/discovery/readout_eqsat.py) | Round and clamp have six valid orders at integral byte bounds. | Preserve both binary32 rounding points, finite intermediates and live uses. |
| [`tile-rows`](../lib/transformations/global-opt/tile_rows.py) | Multiplying packed rows by one weight gives the same ordered products per row. | Same weight SSA value, static full-width slices, matching types, no effects, live rows filling one available tile. |
| [`padded-dot`](../lib/transformations/global-opt/padded_dot.py) | A gather, matrix product and output view implement each logical convolution window. | Static NCHW/OIHW, unit stride and dilation, signed bytes, zero padding, exact index maps, reduction body, initializer and range. |

<details>
<summary>What the certificates establish</summary>

**Readout.** The search starts at the source order, or the declared hardware order for a generated case. It swaps adjacent operations when the endpoints are fixed by rounding or the bounds are ordered. Repeat until the equivalence class stops growing. At a fractional lower bound of 1.5, zero yields 2 if clamped before rounding and 1 after rounding and integer conversion. That swap is unsafe.

The [certificate writer](../src/merlin/compiler/discovery/certificate.py) reads verified xDSL operations and constants. The proof treats finite binary32 results as exact multiples of 2⁻¹⁴⁹ and identifies signed zeros at the final integer exit. It establishes ties-to-even monotonicity and fixation of integral bounds. [Source analysis](../src/merlin/compiler/discovery/contraction.py) separately checks the multiply, conversion and uses.

**Rows.** The [Lean laws](../src/merlin/compiler/discovery/proofs/) quantify over the accumulator step. This preserves per-step rounding as well as signed integer accumulation. The experiment compares tile calls before and after packing. Both row and readout rules produce typed `lean-mlir` rewrites.

**Convolution.** The proof decodes the packed reduction index into channel, kernel row and column. It covers padded accesses for each output coordinate. The Python matcher and projection into Lean remain trusted. Check physical tails, emitted commands and timing separately.

</details>

## Run

Use the [pinned](../sources.lock.json) `opencompl/lean-mlir` checkout and its `lean-toolchain`. Set `LEAN_MLIR` to the checkout and `LAKE` to its Lake executable. Use fresh output directories.

```sh
(cd "$LEAN_MLIR/LeanMLIR" && "$LAKE" build LeanMLIR.Transforms.Rewrite.Rewrite)
merlin design eqsat examples/designs/gemmini/spec --rule readout \
  --lean-project "$LEAN_MLIR" --lake "$LAKE" --out out/readout-checked
python tests/integration/designs/atlas/row_packing.py out/atlas-row-packing \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
python tests/integration/designs/gemmini/replay/validation/eqsat_convolution.py out/conv \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

Add `--program PATH` to `design eqsat` to use an existing program. [The driver](../src/merlin/testgen/eqsat/experiment.py) checks the Lean revision and saves the kernel result when `--lean-project` is supplied. The ATen screen also uses the readout graph. For unsupported domains or bindings, inspect the refusal before seeking a certificate.

[Proof and capsule workflow](derivation-capsules.md) · [Experiment prep](../examples/tutorials/02-experiment-prep.ipynb)
