# E-graphs and dispatch selection

For the 32×32×32 Atlas MXU0 product with column bias and ReLU, both the original placement code at `82899b4bf` and the new search selected one fused region. With the same generated backend, their selected plans, compiled images and Penguin cycles matched. **The search saved 12 of 24 repeat timing executions.** In that experiment, each cut also added a launch and a round trip through device memory. The [single-image control](atlas-test-coverage.md#single-image-control) holds launch count fixed to isolate the effect of the cuts.

## Where the graph fits

[Discovery](../src/merlin/compiler/discovery/virtual.py) checks the ordered recurrence, operand domain, supported exits and escaping values. [Placement](../src/merlin/compiler/placement/selection.py) filters forbidden and pinned choices. The [ordered e-graph](../src/merlin/compiler/placement/ordered_eqsat.py) then groups the remaining device regions by the exact SSA result they produce. A vertical bar separates alternatives in the same class.

```text
P = product(A, W)
B = bias(P, b) | product_bias(A, W, b)
R = relu(B)    | bias_relu(P, b) | product_bias_relu(A, W, b)
```

These three classes and six regions describe four device covers. The full component has 13 covers including host choices. Every path preserves the original reduction order and BF16 rounding points. No associative or distributive rule is assumed. In the negative control, summing 256, 1 and −256 sequentially produces zero. Moving −256 ahead of 1 produces one.

Merlin uses xDSL's `EqsatAddCostsPass` and `EqsatExtractPass` on a clone. The default objective counts logical dispatches. Complete serial region costs can propose a different path before the enumeration budget fills. The baseline stays available even with a limit of one. Existing [placement and replay](dispatch-selection.md#ordered-fusion) verify the selected IDs and outline the original operations in `merlin_iface`. The generated OOT compiler owns physical instruction selection, allocation, DMA, delays and synchronization. It receives the selected SSA program.

A multi-output group, conflicting mapping or extra internal dependency stays on regular cover search. Whole-program cost terms can reverse the local choice. A supplied model can propose a winner, and promotion still requires measured confirmation. The graph is built from admitted regions. It neither proves new arithmetic identities nor enumerates every possible tiling or device schedule.

## Atlas measurements

The [expanded Atlas experiment](atlas-test-coverage.md#atlas-on-this-branch) also covers column scale, subtraction, standalone BF16 boundaries and rounded partial reuse. The smaller experiment below records the original six programs.

One fresh Codex author round started from Merlin's template with the shared scheduler and RTL facts. The round took 610 seconds and passed 7/7 development checks and 6/6 private programs. The local accepted version was `bd22b7f13fc5` (generated code `4bb504a`). No backend code was edited afterward. Inputs used model2MLIR `f19f492`, Atlas design digest `33ed591bd8b4…`, the [pinned Penguin model](../examples/designs/atlas/sims/functional.json) at `2bfb6b41` with RTL numerics and Verilator replay of the corresponding AtlasCore. The qualification program key was `fe4e25b01c5b…`.

| Placement | Logical regions or tiles | Launches | Instructions | Penguin cycles | AtlasCore cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Product │ bias │ ReLU | 3 | 3 | 103 | 10,876 | 1,306 |
| Product + bias │ ReLU | 2 | 2 | 77 | 7,730 | 946 |
| Product │ bias + ReLU | 2 | 2 | 76 | 7,829 | 987 |
| Product + bias + ReLU | 1 | 1 | 50 | 4,683 | 634 |
| Two products, separate weight pushes | 2 | 1 | 57 | 5,087 | 669 |
| Two products, retained weight | 2 | 1 | 55 | 5,087 | 634 |

Each ordered region starts a fresh device image. The two weight experiments instead compile two logical tiles together. The weight choices tied on the declared Penguin objective, so the original choice stayed selected. AtlasCore measured fewer cycles with retention. Both clocks exclude host execution and launch overhead. AtlasCore does not model the complete SoC memory system.

The [grader](../examples/designs/atlas/experiments/compiler/grader/placed.py) executes every cover, checks the guard bytes and every intermediate, then passes the actual readback to the next image. Only device covers enter the comparison. A complete set of deterministic Penguin receipts supplies exact timing bounds for this invocation. Repeated regions must agree on the runner, image, guarded inputs, completed DMA and cycles. The graph paths must match the device catalog.

[Strict dominance](../src/merlin/compiler/placement/bounds.py) skips repeat timing only when a cover's lower bound exceeds the feasible proposal's upper bound and the proposal beats the fixed baseline. Ties and overlapping intervals stay eligible. The surviving comparison uses three alternating pairs, followed by three new confirmation pairs. Missing evidence, a changed receipt, refusal or failed confirmation restores full comparison. Coupled components and partial searches cannot use this shortcut. Shared-weight comparisons are separate.

The exhaustive control uses three comparisons and a confirmation. Bounded search uses one comparison and a confirmation. Those counts exclude initial qualification and weight trials. On the original private panel, one paired grading run took 22.2 and 16.3 seconds respectively, including compilation and RTL checks. Across five frozen generated compilers, the two searches agreed on both plans in all seven paired development or qualification runs.

In a separate run, [automatic placement](../src/merlin/compiler/placement/automatic.py) used the six region costs measured on the development panel with a two-cover limit. Without a runner, Merlin proposed the fused region and kept the split baseline. With the frozen compiler and Penguin it confirmed the proposal over twelve executions. Replaying the pinned plan produced the same interface as exhaustive comparison. This checks reuse of measurements on the same input. A new program needs its own evidence.

An integration check with the separate PyTorch capture changes repeated the matrix and vector stages after requantizing the first result. The fused region ran twice in two launches. The three split regions ran twice in six launches. All four placements matched both intermediate and final goldens. Repeat invocations disable the single-invocation timing shortcut.

## What changes under a small budget

The [synthetic test](../tests/unit/compiler/pipeline/test_dispatch_selection.py) offers every contiguous interval of an ordered chain. Each aligned pair costs one unit. Every other region costs ten. The default enumerator can miss the cheapest combination of small regions. Cost extraction reserves it alongside the baseline.

| Sites | Device regions | Possible covers | Original limit 64 | Cost extraction, limit 2 | Exhaustive or interval optimum |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 36 | 128 | 10 | 4 | 4 |
| 12 | 78 | 2,048 | 10 | 6 | 6 |
| 16 | 136 | 32,768 | 10 | 8 | 8 |

The 16-site control exhausted its 4,096-cover budget at cost ten. An independent interval dynamic program found eight. The two-cover search reported truncation and visited two branch-and-bound states. The 4,096-cover search visited three states and discarded 4,095 by cost **after enumeration**. In a seven-run local microbenchmark the respective planning medians were 17.4 and 30.8 ms, with 698 and 3,550 KiB of peak Python allocations. These timings include cover selection and serial bounds. On the real three-site example the graph added about 1.3 ms. A specialized interval solver is faster on pure chains. Merlin keeps the existing xDSL representation so the alternatives and guards can be inspected and replayed.

A separate deterministic stress test compared 600 randomly restricted chains with the original enumerator over 10,885 paths. Across 3,000 synthetic timing panels, strict bounds skipped 3,327 of 9,000 comparisons. All winners agreed with exhaustive comparison.

## Row packing

The existing [tile-row equality](equality-saturation.md) can now be applied to an explicitly bound source program with `{"pass": "tile.pack_rows"}`. Two products share an identical SSA weight. Their selected output rows fill one tile. The rewrite takes those rows from the two inputs, concatenates them and computes one product. It requires a pure, unseeded mapping, static full-width slices, compatible dense types and no other users of the removed values. Different weights and additional readers keep the original products. The transformed program gets fresh placement pins.

In a separate one-image-per-tile replay, the two-product plan used 64 instructions, 6,294 Penguin cycles and 860 AtlasCore cycles. The packed plan used 32 instructions, 3,147 Penguin cycles and 430 AtlasCore cycles. The independent golden, generated tile interpreter and generated device program agreed on all 1,024 BF16 words for each split of the 32 rows (16+16, 1+31, 31+1, 19+13 and 9+23). Lean checked the projected row identity for all five splits. Host slicing and concatenation were outside the device clock. This experiment is separate from the six generation checks.

## Reproduce

Use the [Atlas placed experiment](../examples/designs/atlas/experiments/compiler/README.md#generate-a-compiler-for-selected-atlas-dispatches) with `--shared-schedule` and `--atlas-core` at preparation. Use the same frozen compiler and panel for `--compare`, `--compare --exhaustive` and `--compare --single-image`. Compare the selected plans and `verification.json` cases, then replay the plans. The graph and comparison receipts are in `dispatch-egraph.mlir` and `dispatch-search.json`.

The following checks require the documented frontend dependencies. The last test exports a PyTorch program, discovers the row rewrite, runs both interpreter choices and checks pinned lowering. The [ordered round trips](../tests/integration/contracts/test_finite_dot.py) exercise 32×32×32, 32×64×32 and 33×34×35 at the interface boundary. Only the single-tile geometry above was timed on device.

```sh
python -m pytest -q tests/unit/compiler/pipeline/test_dispatch_selection.py
python -m pytest -q tests/integration/contracts/test_finite_dot.py -k 'placement_round_trips or virtual_dispatch_covers'
python -m pytest -q examples/designs/atlas/experiments/test_row_packing.py -k packed_capture
```

The ordered search here covers MXU0 with BF16 vector operations. The [larger panel](atlas-test-coverage.md#frozen-compiler-replay) also runs MXU1. End-to-end model performance and a comparison against handwritten Atlas MLIR require separate experiments.
