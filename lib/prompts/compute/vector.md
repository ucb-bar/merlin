---
id: compute/vector
title: Vector processing units
requires: ["vector"]
any: []
facts: ["Machine.units[].lanes", "Machine.units[].in_flight", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.latencies[]", "Design.numerics.formats", "Design.numerics.reductions"]
sources: ["merlin-full-model@e7df771e8: merlin/prompts/rvv_tuning_v1.md", "merlin-full-model@e7df771e8: merlin/prompts/rvv_mining_v1.md"]
---

# Vector processing units

Applies to length-agnostic vector units with a set-vector-length instruction, a vector register
file, register grouping and widening arithmetic. Use it to choose element width, grouping, the
GEMM micro-kernel shape, strip-mining, and how contractions are lowered to fused multiply-adds.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- `VB` = vector register width in bytes (vector register file `row_bytes`); `NREG` = architectural
  vector registers (vector register file `rows`).
- `SEW` = element width in bits of the format in use (`Design.numerics.formats`);
  `VLMAX = G * VB * 8 / SEW` elements for grouping factor `G`.
- `G` = register grouping factor: a group of `G` registers acts as one operand; only `NREG / G`
  groups exist.
- `P_fma` = fused multiply-add latency, `I_fma` = issue interval (`Machine.latencies[]`); lanes
  per cycle from `Machine.units[].lanes`.

## What to measure first

- Achieved MACs/cycle vs `lanes` per cycle for the element width in use.
- Instruction mix of the hot loop: fraction of fused multiply-adds vs loads, stores, moves,
  set-length instructions, scalar bookkeeping. Separate multiply + add where a fused form exists is
  a direct loss.
- Spill/reload instructions (vector stores/loads to the stack) in the hot loop: should be zero.
- Load kinds: unit-stride vs strided vs indexed (gather); the latter are often several times slower
  per element.

## Levers

**Choose grouping from register pressure, not from "bigger is better".** Larger `G` raises
elements per instruction (fewer instructions, longer vectors) but divides the usable groups by
`G`. Pick the largest `G` such that the micro-kernel's live accumulators + operand registers fit
in `NREG / G` groups with no spill.
- Verify: spill count zero; instructions per MAC fall; cycles fall.

**Register-block the GEMM micro-kernel from the register count.** Keep an `MR x NR_v` block of C
in registers, where `NR_v` is a multiple of `VLMAX` along N. Per k: load one B vector group
(`NR_v/VLMAX` groups), broadcast `MR` scalars of A (vector-scalar fused multiply-add), issue
`MR * NR_v/VLMAX` fused multiply-adds. Constraint:
`MR * (NR_v/VLMAX) + NR_v/VLMAX + reserve <= NREG / G`.
- Choose `MR` so `MR * NR_v/VLMAX >= P_fma / I_fma` independent accumulators hide FMA latency.
- Verify: FMA fraction of the loop near `MR*(NR_v/VLMAX) / (that + loads)`; no spills.

**Lower contractions to the outer-product form.** A vector contraction lowered as
broadcast-A x vector-B accumulate (outer-product strategy) maps to fused vector-scalar
multiply-accumulate; a dot-product strategy produces horizontal reductions per output, which are
slow. Prefer the form that keeps accumulators lane-parallel along N.
- Verify: the emitted hot loop contains fused multiply-accumulate and no per-output reductions.

**Use widening multiply-accumulate for narrow operands.** Narrow integer or float operands with a
wider accumulator: widening fused multiply-accumulate consumes `SEW` operands and writes `2*SEW`
accumulators (accumulator groups are twice the operand grouping, so count them double in the
register budget). Quad-widening forms, where declared, need the K bound in
`numerics/int8-int32-accumulation`.
- Verify: no separate extend instructions in the loop; exact results vs reference.

**Strip-mine with the set-length instruction, not a scalar tail.** Loop
`vl = setvl(remaining)` so the last iteration runs with a short `vl`. Hoist the set-length out of
inner loops when `vl` and `SEW/G` do not change; each change costs issue slots.
- For the register-blocked micro-kernel, handle the N tail with a shorter `vl` and the M tail with
  a smaller `MR` variant (generated, not hand-written per shape).
- Verify: exact output for N below `VLMAX`, N = `VLMAX + 1`; set-length count in the hot loop.

**Reductions.** For a full reduction (sum, max), accumulate lane-parallel partials in a vector
register across the whole loop and do one horizontal reduction at the end. Ordered floating
reductions are much slower than unordered; use unordered only if the numeric contract permits
reassociation.

**Prefer unit-stride packed layouts over gather/strided loads.** Pack strided or transposed operands
once (offline for constant weights) so the hot loop uses unit-stride loads. Use strided loads only
when the stride run is short and repacking costs more than it saves — measure both.

**Software-pipeline loads ahead of use.** Load the next k's B group before the current k's FMAs
when registers allow; with in-order issue this hides load latency.

## Legality and numerics hazards

- Tail lanes beyond `vl` are not computed; with a tail-undisturbed policy they keep old values,
  with tail-agnostic they may be overwritten. Never read them as results.
- Changing `G` or the accumulation layout changes floating summation order.
- Widening accumulation bounds K before overflow (integers) or before precision loss (floats).
- Masked operations: inactive lanes follow the mask policy; do not assume zeros.

## Anti-patterns

- Maximum grouping with many accumulators, causing spills inside the K loop.
- Dot-product lowering with one horizontal reduction per output element.
- Set-length instructions re-executed every iteration with unchanged arguments.
- A scalar remainder loop for tails.
- Multiply followed by add when a fused form exists; separate extends before multiply when a
  widening form exists.
- Matching an expert kernel's instruction counts without timing; structure similarity is a hint,
  cycles are the evidence.
