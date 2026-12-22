# E-graphs and dispatch pruning

Design proposal for `feat/atlas-target` at `82899b4bf`. Start with the existing MXU0 matmul → column bias → ReLU experiment. Keep the same capture, goldens, backend, placement IDs and timing protocol.

Use the e-graph to share equivalent computations. Use cost bounds to skip choices that cannot win. Test these ideas separately so we can tell which one saves work.

## What Merlin already does

1. [Ordered discovery](../src/merlin/compiler/discovery/virtual.py) checks the source recurrence, operands and [legal exits](../src/merlin/contracts/numerics/recipes.py). It supplies six device regions on the example. Their boundaries preserve the arithmetic order.
2. [Placement](../src/merlin/compiler/placement/selection.py) groups related sites, deduplicates covers and tries large substitutions early. It keeps the baseline and searches up to 64 covers per component by default. A cover assigns each site exactly once. The example has 13 covers including host placements and four entirely on Atlas.
3. [Branch-and-bound](../src/merlin/compiler/placement/bounds.py) already prunes combinations of **enumerated** covers under a supplied serial cost model. [Automatic placement](../src/merlin/compiler/placement/automatic.py) passes its proposed winner to [compare_choices](../src/merlin/compiler/placement/experiment.py). The measurement queue still includes the other alternatives.
4. The [Atlas grader](../examples/designs/atlas/experiments/compiler/grader/placed.py) qualifies all four device covers, then calls `compare_choices` directly. Each alternative gets three alternating pairs against the baseline. A winner gets three fresh confirmation pairs. It sums Penguin cycles across separate images. Keep mixed host/device plans out of this comparison until a runner times both sides.

## First experiment — reduce timing trials

Use the four [ordered covers](../src/merlin/testgen/support/virtual_dispatch.py) as the exhaustive control. Keep every functional check, including intermediate readbacks. Prune only **repeat timing after qualification**.

These [recorded development results](atlas-smolvla-performance.md#dispatch-selection) use program key `d97229a32b34…`, panel digest `5f1d1e0c741b…` and Penguin binary `0219b6be585a…`. A vertical bar marks a logical dispatch boundary. Launch counts come from the runner.

| Device cover | Regions | Launches | DRAM beats by image | Cycle floor | Recorded device cycles |
| --- | ---: | ---: | --- | ---: | ---: |
| Matmul │ bias │ ReLU | 3 | 3 | 128, 192, 128 | 9,345 | 11,201 |
| Matmul + bias + ReLU | 1 | 1 | 192 | 4,011 | 4,948 |
| Matmul + bias │ ReLU | 2 | 2 | 192, 128 | 6,678 | 8,075 |
| Matmul │ bias + ReLU | 2 | 2 | 128, 192 | 6,678 | 8,074 |

The [pinned Penguin simulator](../examples/designs/atlas/sims/functional.json) uses a [0.5 GHz Atlas clock](https://github.com/ucb-ee194-tapeout/penguin-perfmodel/blob/2bfb6b41e91940bfbea4ce596a665b2ccf669636/src/configs/atlas.rs#L9-L35). Its fastest [DRAM curve](https://github.com/ucb-ee194-tapeout/penguin-perfmodel/blob/2bfb6b41e91940bfbea4ce596a665b2ccf669636/src/hardware/dram.rs#L96-L115) peaks at 738.50 MB/s. The [beat scheduler](https://github.com/ucb-ee194-tapeout/penguin-perfmodel/blob/2bfb6b41e91940bfbea4ce596a665b2ccf669636/src/hardware/dram.rs#L268-L304) serializes reads and writes on one timeline. At peak, the spacing is 32 bytes × 500 MHz ÷ 738.50 MB/s ≈ 21.67 cycles. Round down to 21 and give each fresh image its first beat for free.

```text
image floor = 21 × max(0, completed DRAM beats − 1)
cover floor = sum of image floors for this serial runner
two-image floor = 21 × (191 + 127) = 6,678 cycles
```

Reconcile [checked transfers](../examples/designs/atlas/experiments/compiler/grader/grade.py) with the simulator's DRAM trace. Logical tensor sizes can miss padding, expanded bias and rereads. DMA waits, delays and computation can overlap. Sum the per-image floors only because each image starts a fresh simulator and the grader sums elapsed cycles.

Try the largest legal fusion first. Once the frozen fused image completes in 4,948 cycles under the identical deterministic setup, neither two-region cover can beat it. Both still pass through correctness grading.

The floor held for 310 image executions from five archived development runs of this input. Replaying the table's saved receipts through `compare_choices` reproduced the winner and confirmation using **12 of 24 timed cover executions**. Those 12 cover one comparison and one confirmation. Wall time and full-model performance remain unmeasured in this offline replay.

### Minimal change to test

- Qualification already records cycles for every cover. Compare largest-first ordering with trying the fastest qualified cover first. If deterministic qualification gives the same guarantee and savings, leave the DMA calculation out of the grader.
- Keep Penguin evidence in `placed.py`. Bind it to the simulator hash, configuration, program, images, input frames, reset behavior, timing scope and completed transfers. The 21-cycle floor applies only to this Penguin configuration. A noisy sample cannot establish an upper bound.
- In `compare_choices`, start with one complete component, one occurrence and a fixed baseline. Let the trusted runner supply optional intervals. Skip a trial only when its lower bound **exceeds** a feasible winner's upper bound for the same objective. Record both bounds, evidence and the skipped option in the existing report. Preserve ties, pins, the baseline and fresh confirmation.
- First log proposed skips while running every trial. Fall back to full comparison for missing or inconsistent evidence, refusals or failed confirmation. Leave Gemmini's default queue unchanged. For coupled components keep `bounded_plan` and whole-program confirmation. Reuse or overlap can reverse a local ranking.

## Second experiment — share the work of finding covers

Build a small, acyclic graph from **admitted regions before enumerating covers**. Reuse xDSL's `equivalence.ClassOp` and `GraphOp` as in [readout discovery](../src/merlin/compiler/discovery/readout_eqsat.py) and [row packing](../lib/transformations/global-opt/tile_rows.py). Each class groups ways to produce one specific source value. Each member refers to an existing placement alternative. The vertical bars below separate equivalent producers.

```text
P = matmul(A, W)
B = bias(P, b) | matmul_bias(A, W, b)
R = relu(B)    | bias_relu(P, b) | matmul_bias_relu(A, W, b)
```

Three classes and six members encode all four device paths, which contain eight region occurrences. The two ways to produce B share the same ReLU consumer. All BF16 rounding points stay fixed. An in-memory xDSL round trip over the saved interfaces recovered exactly the same four sets of region IDs. This checks representation only. [Existing dispatch proof graphs](../src/merlin/compiler/discovery/dispatch_proof.py) package whole alternatives after discovery and remain useful for replay.

1. **Build in isolation.** In [automatic placement](../src/merlin/compiler/placement/automatic.py), take the filtered rows from `build_alternatives` and their original SSA roots. For one pure ordered chain, group producers by the exact live result they replace. Check type, layout, external dependencies, reduction order, numerical contract and guards. Preserve the transpose and widening. Follow existing placement for host paths, escaping intermediates, effects, unsupported mappings, shared consumers or conflicting pins.
2. **Check parity.** Walk backward from R. Match each path to existing region IDs and require exactly the same four device covers as exhaustive search. Keep the full catalog. Reuse `selected_plan`, [ordinary outlining](../src/merlin/compiler/interface/materialize.py), verification and golden replay. Only the selected interface reaches the OOT. The backend still owns tiling, allocation, DMA and scheduling.
3. **Propose a path before the cap.** For an additive chain, memoize the best cost to reach each class and its predecessor. Include placement, residency and any state affecting later costs in the key. Keep overlapping intervals. Drop a partial plan only if another reaches the same state with an upper bound below its lower bound and identical possible continuations. This requires per-region evidence before placement. The current whole-cover model and post-compile Penguin traces arrive too late. Use synthetic costs for this test and the existing search when evidence is missing.
4. **Fit the existing budget.** Offer the extracted path alongside the baseline before `_options` fills its queue. Validate every row, dependency, pin and non-overlap constraint. Use the existing option digest, preserve the baseline even at limit one and mark truncated searches incomplete. Require paired confirmation before promotion.

**Test that distinguishes the approaches.** Create eight synthetic sites and 36 legal rows, one per contiguous interval ordered by start then end. Give each aligned pair (sites 0–1, 2–3, 4–5, 6–7) a cost of one and every other row a cost of ten. Start with eight singleton rows. The best of Merlin's default 64 options costs ten. Exhaustive enumeration of all 128 covers and a simple dynamic program over the 36 intervals both found the four-pair plan at cost four. Require the graph to recover it without listing every cover. The interval algorithm is the simpler control.

### First rewrite beyond dispatch boundaries

After parity, reuse the [row-packing rule](../src/merlin/compiler/discovery/tile_rows.py) on virtual tiles. Two full-width slices must share the same weight SSA value and fill one tile. Keep the original and packed result in one class. Extract on a clone, rediscover legal placements and recheck live outputs before accepting a new plan. A changed graph needs a fresh program key. Reject different weights and unsupported layouts. The [Atlas row experiment](../examples/designs/atlas/experiments/row_packing.py) preserved all 1,024 BF16 words. Its negative case reordered the products `256, 1, −256` to `256, −256, 1` and changed the result from zero to one.

Exclude unrestricted reassociation, distributivity and moving bias across the reduction. Sharing a type or matching one golden cannot justify a merge. For future graphs with shared producers, [Tensat](https://proceedings.mlsys.org/paper_files/paper/2021/file/cc427d934a7f6c0663e5923f49eba531-Paper.pdf#page=5) illustrates why independently picking each cheapest subtree can double-count shared work.

## Acceptance criteria

- Extend [the current placement tests](../tests/unit/compiler/pipeline/test_dispatch_selection.py) with a split winner, overlapping intervals, equal bounds, missing evidence, a stale context, failed confirmation and a coupled-cost counterexample. Preserve pinning, incomplete searches and Gemmini's baseline.
- Reuse [the ordered round-trip tests](../tests/integration/contracts/test_finite_dot.py) for M/K/N of 32/32/32, 32/64/32 and 33/34/35. Require the same four device covers, exact outputs and identical replayed interfaces. Reject unsafe K order, unsupported readouts and disappearing live results. Keep MXU1 outside this per-step rule.
- Record covers considered, states visited, peak memory, planning time, comparisons skipped, timed executions, logical regions, physical launches and winning cycles separately. Compare on identical inputs and frozen images. Require zero incorrectly skipped winners. If bounds alone save the same work and the graph brings no additional legal rewrites or planning savings, ship only the simpler change.

When syncing with [incremental migration](https://github.com/ucb-bar/merlin/tree/1f0e21cce02b7cae5c92492b6c474e6bf00957b2/src/merlin/compiler/placement), use its `_trial_queue` and fusion policy for priority. Keep this experiment independent of a rebase, new solver, backend generation or additional capsules.
