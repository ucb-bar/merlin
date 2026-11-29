---
id: numerics/int8-int32-accumulation
title: int8 operands with wide integer accumulation
requires: ["int8_int32acc"]
any: []
facts: ["Design.numerics.formats", "Design.numerics.reductions", "Design.numerics.functions", "Machine.memories[].accumulates"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/quantization/reference/semantics.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/numeric_formats.md", "merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json"]
---

# int8 operands with wide integer accumulation

Applies when contractions take 8-bit integer operands, accumulate in a wider signed integer, and
narrow the result back to 8 bits through scale, rounding, activation and saturation. Use it to
keep results bit-exact against the reference while moving work into the device readout.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Read the contract first

- `Design.numerics.reductions[]`: `operand`, `partial_sum`, `accumulator`, `result` formats and the
  scalar equations `mac`, `add`, `readout` (`Design.numerics.functions`). These, not intuition, say
  where widths change and where rounding happens.
- The reference pipeline order for a quantized linear layer is typically:
  `acc = sum_k a*w` (from zero) -> `+ bias` (integer, one per output column) -> scale (float or
  fixed-point multiply) -> round -> ReLU/clamp -> saturate to the output range -> store.
  Confirm the exact order and rounding for your case; do not reorder stages.

## Overflow bounds

- Signed 8-bit products lie in `[-128*127, 128*128]`, so `max|a*w| = 2^14` (both operands at
  `-128`); with symmetric operands that never use `-128`, `127^2`.
- After K terms: `|acc| <= K * max|a| * max|w| + max|bias|`. Require this `<= 2^(P-1) - 1` for a
  partial-sum width of `P` bits, **at every prefix** of the accumulation, including split-K
  segments summed later.
- Hence `K_max = floor((2^(P-1) - 1 - max|bias|) / (max|a| * max|w|))`. Use the actual partial-sum
  width from the reduction (which may be narrower than the accumulator store element) and actual
  operand ranges if they are known to be tighter.
- If `K > K_max`: split K into segments that each fit, and sum segments in a wider format; or
  prove tighter operand ranges. Never rely on wraparound matching the reference.
- Converting `acc` to binary32 for a float scale is exact only while `|acc| <= 2^24`; beyond that
  the conversion itself rounds and must match the reference's conversion.

## Levers

**Preload bias into the accumulator.** Initialize the accumulator tile with the integer bias
(broadcast per column) instead of zero, then accumulate K. Removes a separate add pass.
- Legal when the reference adds bias in the integer domain before scaling (a float bias is first
  converted to `round_half_even(b / (s_a * s_w))`; check the reference does the same).
- Verify: bit-exact outputs; bias included in the overflow bound.

**Fuse requantization into readout.** Apply scale, rounding, ReLU/clamp and saturation in the
device readout path when the design declares those stages in that order.
- Verify: device output equals reference at every boundary: values exactly at rounding ties,
  at the saturation limits, and at zero for ReLU.

**Fuse ReLU into saturation.** With saturation to `[lo, hi]`, ReLU is the same as raising `lo` to
zero; one clamp instead of two stages.

**Per-tensor vs per-channel scales.** A single scale is per-tensor; a vector over output columns is
per-channel. If the readout holds one scale per command or per column group, partition the output
columns into runs of equal scale and issue one readout per run, or apply per-channel scale on the
vector/host path. Do not average or merge distinct scales.
- Verify: number of readout configurations; exact outputs per column.

**Fold scale chains only when provably equal.** A chain `f32(f32(acc)*s1)*s2` folded into one
`s1*s2` is legal only if no output changes over the full accumulator domain. Prove it (exhaustively
over the reachable range or with an interval argument) or keep the chain; otherwise search for a
single store scale that reproduces every output, and refuse if none exists.

## Rounding modes

- Round half to even (ties to even) is common for float-scale requantization; shift-based
  requantization `(x + 2^(s-1)) >> s` rounds ties up. They differ at exact ties.
- Saturate-then-round vs round-then-saturate can differ only at the limits; match the reference.
- The scale multiply's own rounding (binary32 product) is part of the contract; computing it in a
  wider float changes tie cases.

## Exactness requirements

- Integer accumulation is exact and order-independent while no prefix overflows: loop order, split
  K, tree reductions and tiling may change freely. Verification against the reference is
  **bit-exact**; any mismatch is a bug, not tolerance.
- Requantization is exact only if every stage matches: scale value bits, multiply precision,
  rounding mode, clamp bounds, zero point.
- Check boundary cases explicitly: max-magnitude operands at the largest K, ties, saturation.

## Anti-patterns

- Assuming the accumulator never overflows because test data is small.
- Adding bias after scaling when the reference adds it before.
- Mixing rounding modes between host fallback and device readout for the same operator.
- Collapsing per-channel scales to one value.
- Accepting a tolerance for an integer pipeline.
