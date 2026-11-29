---
id: compute/scalar-host
title: The scalar host core
requires: []
any: []
facts: ["Machine.units[].kind", "Machine.latencies[]", "Machine.syncs[].depth", "Design.software.mappings[].tile"]
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/host_compute.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/packing.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/roofline-and-utilization/reference/levers.md", "merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json"]
---

# The scalar host core

Applies to every design: some core issues accelerator commands, computes addresses, and runs
whatever the accelerator cannot (residual operators, layout transforms, epilogues, control). In a
whole-model run the host is often the largest remaining cost once contractions are accelerated.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## What runs on the host

- Residual operators with no accelerator mapping: normalization, softmax, nonlinear activations,
  gather/scatter, reshapes that are not views, small reductions.
- Layout transforms: transpose, im2col/window packing, padding, tiling into the accelerator's
  operand layout, unpacking results.
- Epilogues the accelerator readout cannot apply (some scales, residual adds, unusual
  activations).
- Command issue and address arithmetic for every accelerator call; configuration writes; waits.

## What to measure first

- Host cycles inside the timed window, split into: command issue, address arithmetic, packing /
  layout, residual compute, waiting on the accelerator. Use explicit counters or a profile; do not
  infer host time as "total minus accelerator".
- Per-kernel share of whole-call time: a contraction made faster on the device may now be
  dominated by its packing.
- Host instructions per accelerator command: high values mean the issue path, not the device,
  bounds a small-tile schedule.
- Cold first call vs warm repeated calls, reported separately.

## Levers

**Prepack constant weights offline.** Weights that do not change between calls are transformed
into the accelerator's tile layout (and quantized, scaled, block-scaled) once at compile or load
time, not per call.
- Legal only when the program proves the tensor is immutable across invocations; keep an
  invalidation path for mutable parameters.
- Verify: packing instructions disappear from the warm call; report setup cost and amortization
  horizon separately.

**Pack activations directly into the device layout.** Gather windows straight from the logically
padded input into the operand layout instead of materializing a padded copy and then an im2col
copy. Deduplicate identical preparation of the same tensor feeding several consumers.
- Verify: intermediate bytes removed; host packing cycles drop; exact output on padded borders.

**Fuse host pointwise work.** Chains of elementwise operators (scale, bias, activation, residual
add, cast) become one loop over the data, ideally fused into the loop that unpacks the
accelerator result, so each element is touched once.
- Verify: passes over memory per tensor; host cycles; exact output per the numeric contract.

**Move epilogues to the device readout when the design supports them.** Bias, per-channel scale,
ReLU/clamp and narrowing applied by the readout path remove a full host pass over the wide
accumulator output.
- Verify: device output equals the host epilogue result at every threshold; host cycles drop.

**Cut issue overhead.** Hoist loop-invariant configuration out of tile loops, eliminate repeated
identical configuration writes, keep counted loops instead of fully unrolled command streams when
code size or instruction fetch hurts, precompute address strides.
- Verify: host instructions per command; whole-call cycles (not code size alone).

**Overlap host work with device work.** Issue the next device commands before doing host work that
does not depend on them, within the queue depth (`Machine.syncs[].depth`); wait only where a host
step consumes device results.
- Verify: host-busy and device-busy intervals overlap in the trace; total cycles fall.

**Use a vector unit for host loops when present.** Residual pointwise and reduction loops belong on
a vector path (see `compute/vector`) rather than scalar code.

## Legality and numerics hazards

- Host reference arithmetic is the contract the device is checked against; changing host
  operation order (e.g. reassociating a floating reduction) needs separate numeric permission.
- Folding a chain of scales into one is legal only when it changes no output (see
  `numerics/int8-int32-accumulation`).
- Prepacked buffers must be invalidated if the weights can change; a stale prepack is a silent
  wrong answer.
- Large static temporaries on the host stack can overflow small stacks; move them to a static
  arena when the frame exceeds the stack limit.

## Anti-patterns

- Repacking or re-quantizing weights inside every call.
- Materializing padded copies, then im2col copies, then tile copies of the same activation.
- Leaving per-element epilogues on the host when the readout can apply them.
- Attributing whole-call time to the accelerator without measuring host time explicitly.
- A separate host pass per elementwise operator.
