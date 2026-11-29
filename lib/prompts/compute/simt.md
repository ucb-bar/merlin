---
id: compute/simt
title: SIMT cores
requires: ["simt"]
any: []
facts: ["Machine.hierarchy.levels[].extent", "Machine.units[].lanes", "Machine.units[].in_flight", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Machine.syncs[].scope", "Machine.latencies[]"]
sources: ["merlin-full-model@e7df771e8: src/merlin/targetgen/generate_prompt.py", "merlin-full-model@e7df771e8: merlin/experiments/llm_kernel_vs_compiler_v0/scripts/run_kernel_agent.py"]
---

# SIMT cores

Applies when the hardware runs many threads grouped into lock-step warps (wavefronts) on one or
more cores, with per-thread registers, an on-core shared memory, barriers within a thread block,
and a launch geometry chosen by the compiler or runtime.

Derive every size from the design facts; never select behavior by shape constants or workload
names; check every rule on held-out shapes.

## Symbols

- `Wd` = warp width (threads per lock-step group), `Wc` = warps resident per core, `C` = cores:
  the levels of `Machine.hierarchy` (outermost first) and their `extent`s.
- `RF` = registers per core, `SM` = shared memory bytes per core (`rows x row_bytes`),
  `Bk` = shared-memory banks (`Machine.memories[].banks`).
- Occupancy = resident warps / `Wc`, limited by `RF / (regs_per_thread * Wd)`,
  `SM / smem_per_block`, and the block-size limit.

## Reading utilization against occupancy

Measure both before changing anything:
- **Low FP utilization, healthy occupancy:** the wrong work is issued. Too many loads, address
  arithmetic, or redundant global reads per FMA. Raise arithmetic per iteration (register-block
  more outputs per thread), reuse shared-memory tiles, remove redundant index math.
- **High utilization, low occupancy:** the machine is starved for parallelism; latency is not
  hidden. Launch more threads/blocks, reduce registers or shared memory per block, or add
  independent work per thread (instruction-level parallelism).
- **Both low:** look for barriers serializing warps, divergence, or memory stalls (uncoalesced
  access, bank conflicts).
- A unit at zero (e.g. a dedicated matrix path, or shared memory) is one you are not using.

## What to measure first

- Cycles, FP utilization, achieved occupancy, and stall reasons if available (memory, barrier,
  dependency, issue).
- Global memory transactions per request (coalescing efficiency) and shared-memory bank-conflict
  replays.
- Fraction of lanes active per issued instruction (divergence).

## Levers

**Coalesce global memory.** Consecutive threads of a warp should access consecutive addresses
along the fastest-varying dimension. Map the lane index within a warp to the contiguous dimension of
the loaded tensor; transpose through shared memory when the consumer needs the other order.
- Verify: transactions per request near the minimum; memory stall fraction falls.

**Tile through shared memory.** For GEMM: each block loads an A tile (`Tm x Tk`) and a B tile
(`Tk x Tn`) into shared memory cooperatively, barriers, computes, barriers, advances k. Size tiles
so `(Tm*Tk + Tk*Tn) * bytes * stages <= SM / blocks_per_core`.
- Costs: barriers and shared-memory footprint lower occupancy.
- Verify: global bytes per FMA drop by about the tile reuse factor; cycles fall.

**Register-block per thread.** Each thread computes an `rm x rn` sub-tile held in registers; per
k it loads `rm + rn` values from shared memory for `rm*rn` FMAs. Grow `rm x rn` until registers
start limiting occupancy below what hides latency.
- Verify: FMA fraction of issued instructions rises; occupancy stays adequate.

**Avoid shared-memory bank conflicts.** Threads of a warp touching different addresses in the same
bank serialize. Pad row strides (add one element per row when the row stride in words is a
multiple of `Bk`), or swizzle the column index by the row.
- Verify: bank-conflict replays near zero; shared-memory throughput up.

**Limit divergence.** Branch on warp-uniform values; move boundary checks to whole-warp
granularity; handle tails with predication rather than divergent loops; pad tiles so the interior
needs no checks.
- Verify: active-lane fraction near one in the hot loop.

**Double-buffer shared memory.** Load tile k+1 into the second buffer while computing tile k; one
barrier per stage instead of two.
- Verify: memory stall cycles fall; correctness on the last stage.

**Choose launch geometry from the hierarchy.** Block size a multiple of `Wd`; grid at least enough
blocks to fill all `C` cores with the resident-warp count the resources allow; split K (with a
second reduction) only when output blocks are too few to fill cores.
- Verify: per-core busy fraction balanced; no core idle at the tail of the grid.

## Legality and numerics hazards

- Every thread of a block must reach the same barriers; a barrier inside a divergent branch
  deadlocks or is undefined.
- Shared-memory reuse needs a barrier between the last read of a stage and the next write into it.
- Split-K and tree reductions in shared memory reorder floating sums; state the tolerance.
- Ownership: where the runtime owns warp spawning and barriers, the kernel must not re-implement
  them; emit plain per-thread compute over pointer operands as the contract requires.
- Out-of-range threads must neither load past buffer ends nor store.

## Anti-patterns

- Raising occupancy when occupancy is already healthy and FP utilization is low: more threads
  issuing the same wasted work.
- Column-wise global access by consecutive threads.
- Per-element bounds checks in the inner loop.
- Block sizes not a multiple of the warp width.
- Judging a change by occupancy alone; cycles and FP utilization decide.
