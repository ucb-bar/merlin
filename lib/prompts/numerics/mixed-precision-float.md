---
id: numerics/mixed-precision-float
title: Mixed-precision floating point
requires: []
any: ["bf16", "fp8"]
facts: ["Design.numerics.formats", "Design.numerics.reductions", "Design.numerics.functions", "Machine.units[].lanes"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/numeric_formats.md"]
---

# Mixed-precision floating point

Applies when contractions take narrow floating operands (bf16, fp16, fp8 variants) and accumulate in
a wider float. Use it to decide where rounding happens, which reorderings are allowed, and how to
state and check tolerances.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Read the contract first

From `Design.numerics.formats` and `Design.numerics.reductions`:
- Operand format(s): exponent/mantissa bits, bias, whether infinities/NaN exist (some fp8 variants
  have no infinity), subnormal support.
- Product: exact (operands' mantissas multiplied without rounding, as in a fused MAC) or rounded to
  some format.
- Partial-sum / accumulator format and where each addition rounds; whether the hardware sums
  several products before one rounding (a multi-term fused adder).
- Readout: conversion from accumulator to result format, rounding mode (nearest-even, truncation,
  stochastic), saturation vs overflow-to-infinity.

## Rounding points

- Each rounding point is an error source: product rounding, each accumulator addition, a
  multi-term adder's single rounding, readout narrowing.
- A narrow product with a wide accumulator: products of two bf16 or fp8 values are exact in
  binary32 barring exponent overflow or underflow (mantissa bits add up below its precision), so a fused-MAC into binary32 rounds only at
  the addition.
- Accumulating in the narrow format loses precision quickly for long K; require a wide accumulator
  unless the contract says otherwise.

## Why reassociation changes results

- Floating addition is not associative: `(a+b)+c != a+(b+c)` in general. Any change to the order
  of the K sum — tile size along K, split-K, tree vs sequential, lane-parallel partials, vector
  grouping — changes results in the last bits, and with cancellation, by much more.
- Therefore a schedule change that only reorders K is a numeric change. Either the contract grants
  reassociation (state the bound), or the order must match the reference.
- Integer-style reasoning ("same products, same sum") does not hold.

## Subnormals and special values

- Hardware may flush subnormal inputs and/or outputs to zero; the reference may not. Small
  activations or gradients near the bottom of the range differ entirely.
- fp8 formats have very few exponent bits; scaling (per-tensor or per-block, see
  `numerics/block-scaled`) usually keeps values in range; check the reference applies the same
  scales.
- NaN/infinity propagation and saturation-on-overflow differ between formats; the narrowing
  conversion at readout decides which.

## Levers (with their numeric cost)

**Keep the accumulator wide across all of K.** Do not read out and re-narrow partial sums between K
tiles; keep them in the wide accumulator (see compute prompts).
- Verify: error vs a high-precision reference does not grow with K.

**Split K only with permission.** Split-K or tree reductions increase parallelism but reorder sums.
- Verify: error within the stated tolerance on adversarial inputs (large-magnitude values with
  cancellation), not only random data.

**Fuse the epilogue in the wide format.** Apply bias, scale and activation before narrowing, in the
accumulator format, if the reference does; one rounding at the end.

**Use the narrowest legal operand format.** Converting operands to the narrow format is itself a
rounding; it must match the reference's quantization (same rounding mode, same scales).

## Stating tolerances

- State tolerance per output as `|y - y_ref| <= atol + rtol * |y_ref|`, and derive it from the
  error model rather than from observed differences: a sum of K products in a format with unit
  roundoff `u` has error bounded by about `K * u * sum_k |a_k*b_k|` for sequential accumulation
  (about `log2(K) * u * ...` for pairwise/tree).
- Report max absolute error, max relative error away from zero, and the count of mismatches in
  units of the last place of the result format.
- Compare against a reference computed in higher precision, and separately against the
  bit-reference of the declared order; a pass against one is not a pass against the other.
- Include held-out inputs with large dynamic range, cancellation, values near format limits, and
  subnormals.

## Anti-patterns

- Declaring a reorder "exact" because random tests passed.
- Tolerances tuned until a failing case passes.
- Narrowing partial sums between K tiles.
- Ignoring flush-to-zero differences between device and reference.
- Changing tile K and reporting only cycles without re-checking numerics.
