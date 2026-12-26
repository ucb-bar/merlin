# Gemmini library study

[gemmini-library.yaml](gemmini-library.yaml) asks whether the transformation library helps an agent.
Both arms start from the same generated compiler, which already cuts each product into blocks that fit
the memories. Both can write passes, read the scheduling IR and test a pass with `oot_compare`. Only one
arm can read the library's passes, call them by name and see them suggested in its brief.

Compare the held-out speedups over the seed first, then the time and tokens each run took to reach its
best grade. The held-out shapes appear in no earlier study. For reference, the seed plus the four dense
library passes, with no agent, is 1.20x faster than the seed on the development shapes and 1.38x on the
held-out ones (`spike-timing` estimates). An arm that adds value beyond the library has to beat that.

Prepare and run it like the scheduling study below, with its own directories under
`out/experiments/gemmini/gemmini-library`.

# Gemmini scheduling study

[Scheduling artifact evaluation](../tutorials/05-experiment-scheduling-dialect.ipynb)
prepares both study YAMLs, runs the no-agent compiler comparison, launches a
selected matched study, and reads its frozen and historical evidence. Use the
Merlin frontend kernel with the pinned Codex CLI on `PATH`. The default review
mode reads the recorded artifacts.

## Scheduling interface ablation

[gemmini-scheduling-ablation.yaml](gemmini-scheduling-ablation.yaml) compares
access to Merlin's scheduling broker with six matched pairs. Both arms get the
same generated, resource-aware compiler, shared transformation library, target
spec, development cases, grader, and 30-minute authoring budget. The control
can read and edit its compiler and use the ordinary OOT commands. Both arms
can call the same compiler passes. The treatment also has the scheduling broker.
Expert kernels and CCA are excluded. The evaluator keeps the previous study's
solutions and the sealed cohort outside the author workspace.

The development panel includes the Figure 10 anchor, decode, and independent
M, K, and N tile boundaries. Both arms promote their best verified development
score within the same budget. The per-case floor is 0.99× the shared seed.
Incomplete timing, a missing command check, or an incorrect result invalidates
the grade. Freeze the compiler before evaluating six new shapes.

For each matched pair, report how many frozen compilers passed every check,
then compare geometric mean speedup and the worst case where both passed.
Keep failed pairs visible. Report elapsed author and grader time, invalid
candidates and successful broker checks alongside those outcomes. Keep
development and held-out scores separate.

Keep a fixed compiler with no agent as a reference and score any existing
library-only pipeline under the same grader before opening authoring. Keep the
paper object as an evaluator-only reference on the shared anchor with identical
inputs, cold harness, and pinned engine. Those comparisons give separate
reference points for optimization headroom and compiler performance.

Prepare the ablation and inspect its plan from the repository root.

```sh
study=examples/experiments/gemmini-scheduling-ablation.yaml
root=out/experiments/gemmini/gemmini-scheduling-ablation
prep="$root/preparation/ablation"
run="$root/runs/ablation"
merlin agent prepare "$study" --out "$prep"
merlin agent study "$study" --prepared-inputs "$prep/prep.json" --out "$run" --plan
```

The plan shows the two grants and six repeat IDs. Before committing the full
study budget, run one complete pair with `--repeat 0` and check the timings
for authoring and grading, numerical and command evidence, and which broker
actions were used. Use the same run directory when starting the remaining
pairs. Use `--evaluate-frozen` after authoring has closed for the study.

## Scheduling coverage

The Figure 10 follow-up and the dense ablation use single-dispatch matrix
products to study local scheduling. Qualify other scheduling behaviors on
focused compiler tests with the numerical contract and target held fixed. Each
test should execute both its ordinary route and a case whose changed constraints
require a different selection or fallback.

| Compiler test | Scheduling behavior | Evidence |
|---|---|---|
| Matrix panel schedule | Operand residency, transfer width, early issue, and capacity-checked slot reuse in SCF | Exact output, LHS and RHS bytes by operand, first-compute position, fences, and paired cycles |
| Shared and connected projections | Program placement, ownership and completion across dispatches in a host program | Exact final and externally observed intermediate results, executed load counts, and call ordering through a branch or loop |
| Rolling convolution and scaled readout | Affine access windows, counted SCF, and preservation of the rounded or saturated result | Row-address and wait replay, a pointwise fallback, and a rejected numerical mismatch |
| Checked transfer and host task | Affine and MemRef DMA, Transform composition, Bufferization, Async, and Shard | Transfer ranges and completion, pass receipts, CPU task and collective outputs, and a separate RTL test for Gemmini's supported transfer path |

The transfer tests distinguish host Async and Shard execution from
Gemmini's synchronous device completion. Use the Gemmini command stream to
qualify that hardware route. [Scheduling walkthrough](../tutorials/05-scheduling-dialect.ipynb)

For the Figure 10 anchor, vary operand residency with the transfer width
held fixed, then vary transfer width with the residency policy held fixed.
Measure the joint case as well, since wider moves can change the cost of
retaining an operand. Use the same cold input capture on Annotated Spike and
gsim and record requested bytes per operand as well as full forward cycles.
Then test the frozen rule in mixed programs and full models with their normal
entry points. Report the local and end-to-end measurements separately.

## Figure 10 follow-up

[gemmini-scheduling.yaml](gemmini-scheduling.yaml) defines the Figure 10 follow-up.
Both arms start from one generated compiler using one output tile per block.
They can edit the compiler and use the same shared transformations. The
treatment also gets the scheduling broker. Both arms use Sol with high
reasoning and exclude CCA and expert kernels.

| Phase | What Merlin does | What to inspect |
|---|---|---|
| Prepare | Export signed INT8 PyTorch matmuls, compute CPU goldens, lower through model2MLIR, and check the resulting interfaces. Generate and pin the OOT seed. | `prep.json`, `dense/seed/seed.json`, and each cohort's `package.json` and `bundle/` |
| Admit the seed | Run offload checks and the primary matmul on the pinned cycle model before opening the authoring window. | The seed's stage verdict and timing receipt |
| Compare authoring | Check the exact result and replay the executed RISC-V accelerator instructions against the commands IR. Record wall time to the first verified 10% cycle reduction on `16×2048×2048`. | `results.md`, `results.json`, per-round verdicts, and command receipts |
| Evaluate frozen compilers | Run the same compiler policies on five sealed shapes spanning row-tile and independent K/N boundaries. Every shape needs exact results, checked commands, and at least 0.99× the seed's modeled performance. | Each run's `final/` verdict and paired profiles |

The study runs three matched pairs with a 30-minute authoring window and a
separate grading drain. Runs stop on a qualifying grade. The report shows
threshold misses as censored observations at the last observed grade or
grading deadline, whichever came first. The original paper allowed further
optimization. Its final executable comparison and the 60-minute M=24 result
are useful follow-up checks. This study measures broker access with a common
compiler library. A comparison of the full scheduling abstraction would also
vary the authoring surface while keeping the starting compiler and checker
semantically equivalent.

Report time to target and cycles of the frozen compiler separately. A fast
compile on the anchor can leave a smaller gain on a changed geometry. Read
the held-out rows individually, especially the K and N tails. For a study
that isolates constructing a schedule, choose a transformation the common
seed cannot already realize by changing a planner option. Keep the same
checking code and allow both arms to author a reusable rule.

## Historical comparison

The MLSys no-expert pair measured 595.37 seconds for the inherited scheduling
tools and 309.12 seconds with the checked scheduling grant. It started from
Fresh6 at 1,380,088 modeled cycles. Both frozen builds reached 1,057,221
modeled cycles. The archived control and treatment compiler snapshots are
`b230ab2f4c5fd25c6dbeadc105dbcad264ba1658` and
`1f7012756bdf34e3ab456cb7865cdec47b0a49c7` in `gemmini-mlir`, with
setup and convergence records under `experiment/`.

Both studies use Sol at high reasoning, one author per run and no expert
kernels. The historical study used a four-CPU affinity mask and a two-CPU
quota per run. The current preflight reports a 32-CPU shared allowance and
two concurrent author runs. The current study keeps the shape and 10%
milestone. Its generated seed, timing model, and broker treatment define a
new comparison. Normalize each candidate to its own study's seed and
compare author latency in seconds.
Runtime checks use the pinned `spike-timing` engine. The command checker
also replays the same linked executable with functional Spike and verifies
each issued instruction and register operand in the timed window. RTL uses
the same executable, with its own cycle counter and separate receipt.

The [saved Figure 10 follow-up](../../out/experiments/gemmini/gemmini-scheduling/runs/figure-10-verified/README.md)
indexes the matched authoring runs, frozen shape checks and compiler artifacts.
The [cold RTL replay](../../out/experiments/gemmini/gemmini-scheduling/preparation/figure-10-rtl-comparison.json)
compares the seed, maintained blocked compiler and promoted agent compiler
under a common exact-check harness.

The [paper archive audit](../../out/experiments/gemmini/gemmini-scheduling/preparation/paper-archive-audit/README.md)
compares the archived Figure 10 kernel with the promoted compiler on the
same input bytes, harness and current pinned runners. Use this comparison
for the change between compiler generations. The current study's seed
provides its own development baseline.

Run from the repository root. Use a Merlin Python environment with PyTorch and
model2MLIR for preparation. Have the pinned Codex CLI and Gemmini toolchain and
Annotated Spike installed before running `prepare`. The study and frozen evaluation
can use the regular Merlin environment after preparation.

```sh
study=examples/experiments/gemmini-scheduling.yaml
prep=out/experiments/gemmini/gemmini-scheduling/preparation/figure-10
merlin agent prepare "$study" --out "$prep"
merlin agent study "$study" --prepared-inputs "$prep/prep.json" --plan
```

To run the six agent sessions and then evaluate their frozen compilers, use a
single explicit run directory for both commands.

```sh
run=out/experiments/gemmini/gemmini-scheduling/runs/figure-10
merlin agent study "$study" --out "$run" --prepared-inputs "$prep/prep.json"
merlin agent study "$study" --out "$run" --prepared-inputs "$prep/prep.json" --evaluate-frozen
```

## Does the timing model pick the faster compiler?

[Gemmini pass ranking](gemmini-timing-ranking.yaml) is an evaluator-only study.
Supply a frozen, trusted OOT compiler with both named passes in
`dialect/transforms/pipeline.json`. The runner creates a full copy and omits one
pass per variant. It refuses a missing or ambiguous pass. Use a fresh output path
outside the compiler and configure the pinned simulator builds for the target.

```bash
python -m merlin.verification.ranking_study \
    examples/experiments/gemmini-timing-ranking.yaml "$COMPILER" \
    --out out/ranking --jobs 6
```

The seed controls input generation and the order of the separate cost replay.
Every build must pass its embedded checks with identical ELF bytes on Annotated
Spike, gSIM and Verilator. The two RTL simulators must agree on cycles. Each
distinct ELF is timed again on the first allowed CPU (override with `--cost-cpu`),
alternating simulator order. This is execution time after acquiring a CPU slot.

- `protocol.json` records the compiler files, worker count and affinity.
- `binaries.csv` has one row per digest and `pins.json` identifies each engine.
- `pairs.csv` reports signed percentage savings from enabling each pass. Filter
  to `status=changed` for a direction test. Unchanged or repeated binaries add
  no evidence for ranking. Comparisons of the same shape share one control.
- `decisions.csv` compares the RTL cost of the model's choice to the minimum
  RTL cost for that shape. Exclude `choices=1` from the choice statistic.
  Tied model predictions charge the worst RTL result among the tied choices.

Recompute the tables from saved executables and receipts without simulating again.

```bash
python -m merlin.verification.optimization_ranking out/ranking \
    --control full --ablations short narrow --engines spike-timing gsim verilator
```
