# Scope of the generated proofs

After this page you can say what each **proof** in a capsule covers and reuse one for a shorter reduction.

| Claim | What is proved, and under which condition |
| --- | --- |
| Fusion or dispatch | A partition composes disjoint regions, if each preserves its live inputs, outputs and state |
| Scaled readout | Conversion, binary32 multiplication, rounding and clipping at a fixed finite scale. Moving ReLU through needs a nonnegative scale |
| Calibrated byte exit | The multiplier is the ratio of accumulator step to output step, rounded to binary32 |
| Floating-point tile | One step over its declared exponent and accumulator domain, by a solver |

Model accuracy, physical execution and timing are outside all four.

## A proof for a shorter reduction

With operand magnitudes bounded by `A` and `W`, a **dot product** over `L` terms is at most `L × A × W`. For signed bytes a 16-term panel is bounded by `16 × 128² = 262,144`, inside a signed 20-bit partial sum. The bound covers every shorter prefix, so the proof for K = 64 also serves K = 15:

```sh
merlin design prove-prefix "$SPEC" --mapping matmul \
  --smaller-k 15 --larger-k 64 --out out/scratch/prefix-proof \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

The arithmetic is covered. Padding, addresses and stores of the tail are not, so keep a native test for those.

## Down to the object file

For the bundled Gemmini design, translation validation follows a placed program through tile IR, ISA fields, LLVM and the RV64 object. The commands are in the [repository format](../07-out-of-tree-compilers/README.md). It covers straight-line signed products on full tiles.

Next: [Equivalence of regions and mappings](equivalence-of-regions-and-mappings.md)
