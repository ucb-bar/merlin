# Gemmini compiler construction study

## Compare with the paper's four-hour compiler

Use one [EL3 development run](study-development-el3.json) for the immediate comparison. It starts fresh with Sol high, uses the staged harness, and gives the author four hours on 20 CPU slots. It supplies hardware facts and legal fusion, dispatch and residency choices. The author writes the target lowering and compiler policy. Expert kernels, reference schedules, CCA, checked scheduling IR and library transforms are withheld.

The comparator is `F10-FULL-NOREF-NOCCA`, the four-hour construction compiler shown as “Merlin, no expert kernels” in Figure 8. The paper's E3 scaffolding result is a separate result in Figure 9. Current EL3 is the experimental setup for the new compiler. The frozen evaluation measures both compilers on the original 89-case panel using pinned Annotated Spike. Keep paired speedup and coverage together.

- **Figure 8** covers 16 main workloads and four held-out shapes. Restore the original plot data for IREE, TVM, Voyager, expert Exo, iterative agentic optimization, both Gemmini libraries, and both historical Merlin versions. The archived data retain the arithmetic and correctness flags and the missing bars.
- **Figure 12** uses 55 distinct shapes across 11 sweeps. It shows no-FSM software, automatic FSM, no-expert Merlin, and Exo-refined Merlin. The 89-case evaluation also includes the VALID convolution cases that the figure omits.

Run this after frozen grading. The figure data directory is the restored `paper-v1/figures` directory from the reported figure archive. The CSVs retain the reported utilization and append the new compiler's estimated utilization, computed as useful MACs divided by cycles and the 256 MAC/cycle peak.

```sh
merlin oot paper-libraries \
  --archive "$PAPER_KERNEL_ARCHIVE" \
  --panel "$MERLIN_PAPER_FIXTURES" --captures "$MERLIN_PAPER_CAPTURES" \
  --out "$PAPER_LIBRARY_OUTPUT"
merlin oot paper-figures \
  --catalog "$MERLIN_PAPER_FIXTURES/cases.json" \
  --figure-data "$PAPER_FIGURE_DATA" \
  --coverage "$PAPER_COVERAGE" \
  --libraries "$PAPER_LIBRARY_OUTPUT/libraries.json" \
  --out "$PAPER_FIGURE_OUTPUT"
```

The library replay uses the original software and FSM objects, the original inputs and independent exact outputs, and the same warmed call protocol and Spike model as the frozen compiler. The figure summary reports paired speedups and how many cases contributed to each one. The current cycle model can execute stock hardware loops for correctness but leaves their timing unresolved. Use the paper FireSim image for the matched stock FSM comparison. Keep the library archive and figure inputs in evaluator custody.

For hardware comparison, replay a frozen ELF with `MERLIN_FINAL=1 merlin runtime run-elf "$ELF" --sha256 "$ELF_SHA256" --target gemmini --engine firesim --out "$FIRESIM_RESULTS/$CASE"`. Use the ELF and hash from the frozen grading receipts. Pass `--firesim "$FIRESIM_RESULTS"` to the figure export. It verifies the same ELF, hardware configuration and AGFI before appending a hardware point. The current harness measures one warmed call. The archived native points use a median of five warmed calls. The external bars retain their published hardware, arithmetic and measurement scope.

To measure the compiler and stock FSM with the same harness and FPGA image, use `MERLIN_FINAL=1 merlin oot paper-firesim --coverage "$PAPER_COVERAGE" --libraries "$LIBRARY_RESULTS" --case G01 --out "$HARDWARE_RESULTS"`. Add a `--case` for each desired workload. Use `--plan` to verify the binary hashes without starting the FPGA. Pass `--firesim "$HARDWARE_RESULTS/candidate" --firesim-libraries "$HARDWARE_RESULTS/gemmini-fsm"` to `paper-figures` with the same `--libraries` manifest. The comparison reports the number of paired FireSim points and their geometric-mean speedup for each figure.

## Four-condition tooling study

[study-paper.json](study-paper.json) runs four conditions with three repeats each. Use this matrix when measuring the separate effects of the compiler framework, harness and optimization tools. [paper-comparison.json](paper-comparison.json) records that design. The earlier [qualified study](study-qualified.json) gives every arm xDSL and prepared infrastructure.

| Condition | Author receives | Main comparison |
| --- | --- | --- |
| EL1 · Agent-only native MLIR | Authored target spec, upstream MLIR/LLVM, public tests and a submission ABI. One author writes target recognition, lowering, scheduling, and host/device integration. | Establish what an agent builds with the same tests and ordinary compiler tools. |
| EL2 · Compiler framework | EL1 inputs plus xDSL, spec-generated tile and ISA dialects, OOT scaffold, frontend inspection, the placed-MLIR boundary and shared host runtime. The agent writes physical target lowering. | EL2 vs. EL1 measures the framework as a package. |
| EL3 · Agentic harness | EL2 compiler tools plus staged prompts, parallel author exploration within the budget, asynchronous grading, and promotion with regression checks. | EL3 vs. EL2 measures the orchestration package. |
| EL4 · Optimization tools | EL3 plus legal fusion, dispatch and residency catalogs, checked scheduling, the transformation library, optimization guides, CCA for the agent's own emitted code, and CIRCT-derived facts. | EL4 vs. EL3 measures the optimization package. EL4 vs. EL1 measures the complete system. |

EL1 and EL2 use the same single-author loop and receive the same evaluator feedback. EL3 and EL4 use the same orchestrator and feedback. Keep the neutral ABI runner and checker available to every arm. The runner compiles and executes one submitted candidate, reports the same public test results and cycles, and supplies no compiler code. Record runtime, toolchain, budget and agent configuration by digest. [Harness](../../../../../src/merlin/agent/loops/compiler.py)

## Development without CCA, scheduling IR or library passes

Use [study-development-el3.json](study-development-el3.json). It gives one fresh run the EL3 harness, plus RTL facts and public fusion, dispatch and residency witnesses. The author writes the target lowering and its own scheduling policy. The tool grant is `EL3-cca` in both plans. The development study adds tools through its [run configuration](run-development-el3.json).

Use [study-el3-team.json](study-el3-team.json) for rolling integration. Its persistent performance lead owns dense scheduling and shared compiler contracts. Two independent authors handle convolution and shared projection/readout. Every arm starts from the accepted functional compiler and receives its public witness cases. The CPU pool reserves four slots for prioritized focused replays. A separate worker tests proposed integrations against the broader panel while authors continue. The team record includes the source commits, witness IDs, grade times, and accepted changes. Compatible edits can merge within one file. Conflicting edits need a follow-up authored change.

For a short comparison, prepare [study-el3-forks-continuation.json](study-el3-forks-continuation.json) and [study-el3-team-continuation.json](study-el3-team-continuation.json) with the same inputs, then run each with `--continue-from "$FUNCTIONAL_RUN" functional`. The receipt records the resolved seed commit. Run sequentially with the same 20 CPUs and Codex version. The only stage in each continuation is performance. The four-hour team study starts from the generated scaffold and runs its own functional stage.

From the repository root, export public tests from the visible development bundle and prepare a receipt with the named inputs in the study's `preparation` section. The other inputs are the captures, fact files, and timing panels described by the [grader](grader/README.md).

```sh
export MERLIN_CPUS=20
python -m merlin.testgen.workload.public_tests "$MERLIN_PUBLIC_FRONTEND_BUNDLE" out/public-study-tests
export MERLIN_PUBLIC_STUDY_TESTS="$PWD/out/public-study-tests"

study=examples/designs/gemmini/experiments/compiler/study-development-el3.json
merlin agent prepare "$study" --out out/preflight/development-el3
merlin agent study "$study" --prepared-inputs out/preflight/development-el3/prep.json --plan
```

The study command starts authoring when run without `--plan`. Use the same `--out` for authoring and subsequent `--evaluate-frozen` so held-out grading reads the intended promoted tag. For the paper matrix, substitute `study-paper.json` and use a separate receipt.

## Tests and preparation

Give EL1 the same authored target semantics, ISA, and numerical requirements as every arm. The only generated experiment material visible to EL1 is the public test set. Publish the public PyTorch programs, their standard unplaced test MLIR, inputs, and test instructions. Keep reference outputs in evaluator custody and return verdicts. Submit the same unplaced program and numerical contract to evaluation in all four conditions. EL1 receives that graph directly. The assisted framework starts from that graph and performs its own placement and outlining. Keep prep time, calibration cost and any manual setup visible in the report.

Separate public tests from the preparation tree. The compiler receives each test input program without its fixture directory. Keep held-out operand data, goldens, historical timings and other arms' output private to the evaluator. The native baseline author gets no generated dialect definitions, OOT repository, TorchAO adapter, legalized operator roster, placement plans, fusion candidates, timing hints, RTL extractions, scheduling IR, transformation library, lifted kernels or reference schedules. Access to authored hardware information and hardware limits stays common.

All arms use the same numerical cases. The panel checks exact integer outputs, agreed floating tolerances, and compute commands observed inside the measured invocation of the linked ELF. Separate RTL trace checks sample command legality, writes and completion. A successful offload check establishes device work in that invocation. Per-site coverage and complete schedule claims need additional evidence. [PyTorch corpus](../../../../../src/merlin/testgen/workload/pytorch_corpus.py) · [Grader](grader/README.md)

## Tool inventory and readiness

| Tool | What it contributes | Evidence and remaining integration |
| --- | --- | --- |
| Test derivation and independent verification | Spec and RTL obligations, ATen and application-graph coverage, shape and arithmetic boundaries, CPU PyTorch goldens, functional and performance panels | Use it to generate and grade everyone's tests. Keep the author-facing export separate from the evaluator bundle and other prep artifacts. |
| Spec-generated dialects and OOT | Typed virtual tile operations, machine instruction definitions, staged conversion hooks, and checked host/device linkage | EL2–EL4 start from the generated scaffold. EL1 implements the neutral RV64 object ABI with upstream tools. |
| PyTorch, TorchAO and model2MLIR | A pinned numerical recipe and a common compiler input | The assisted arms can inspect the public frontend bundle. Report recipe selection and accuracy against FP32 separately. |
| Fusion, dispatch and residency | Legal region enumeration over SSA, compatible covers, and replay of public witnesses | EL2 and paper EL3 use basic framework placement. The development EL3 and EL4 grant dispatch inspection and replay. |
| Scheduling dialect | Represents movement, waits, resident data and dependency constraints | EL4 can verify authored schedule IR. Connect it to a candidate-owned encoder and measure the resulting commands before attributing a benefit to the dialect. |
| Transformation library | Global layout rewrites and reusable scheduling families for dense tiling, shared operands, rolling windows and readouts | EL4 can read the source, apply global passes through `lower_bundle`, and bind target-independent families to its own lowering. Record each applied pass and its IR change. |
| CCA | Lifts and compares emitted commands, recovered operands and instruction provenance | The current Gemmini agents lifted their own compiled objects. The main study can use those outputs for diagnosis. Reading or lifting expert kernels is a separate refinement treatment. |
| CIRCT | Supplies RTL-derived widths, geometry, storage, interfaces and command facts with source provenance | Pre-extraction and lookup work for the Gemmini study. EL4 can query the facts. Keep the same independent RTL grading for every arm. |
| Harness and prompt library | Snapshotting, staged authoring, independent grading, parallel exploration and trait-matched guides | EL3 and EL4 share the staged harness. EL4 and the development variant can query optimization guides. |
| Equality saturation and Lean | Generate obligations for equivalent rewrites and provide bounded translation evidence | Use confirmed identities and applicable proofs for evaluator work. Report proof coverage and the domain of each proof. |
| Simulator and runtime | Functional Spike, Annotated Spike, RTL and FireSim, with a common native invocation and measured scope | Use Annotated Spike for development. Verify representative frozen winners on RTL or FireSim, and publish the timing protocol and exact binary and hardware identities. |

[Library and compiler interfaces](../../../../../docs/library.md) · [Scheduling](../../../../tutorials/05-scheduling-dialect.ipynb) · [Transformations](../../../../tutorials/06-transformations-lib.ipynb) · [CCA](../../../../tutorials/07-cca.ipynb)

## Baselines and claims

Compare the four agent conditions on correctness, observed device work, time to first correct compiler, time to first passing performance threshold, and final held-out performance. Use the same grading seeds across arms. Give each run 20 CPU slots, including runs with parallel workers. Track aggregate token use, queue time, grading time, build and numerical failures, missed milestones, hangs and timing failures. The runner caps author turns at the four-hour deadline and gives in-flight grading up to 15 more minutes. If the current stage runs out of time, the latest promoted snapshot remains eligible for held-out evaluation.

- **The archived Merlin no-expert compiler** is the longitudinal control. Replay the 89-case frozen panel with the original tensors, live outputs and warm-call scope. Report matched timing-engine ratios and coverage. Keep the paper's FireSim data visible alongside new measurements on the same engine.
- **The Gemmini software/no-FSM library** is the direct command-issue performance control. **Stock FSM** is the deployment reference with its hardware-loop scheduling enabled. Report both when the exact arithmetic, hardware build and measurement scope match.
- **Adapted IREE or TVM** are independent compiler controls where a verified target path exists. Prioritize one complete matched adaptation before widening the comparison. The paper's IREE attention and language-model-head results used FP32 on Rocket. Voyager's adapted vector work also ran on Rocket. Keep those figures contextual unless the route and numerical contract are qualified on Gemmini.
- **An iterative kernel agent under the same budget** is optional for a claim about kernel tuning. Score it on the kernel panel and report its workload scope. The historical iterative baseline had 48 cores and a different stopping rule. A compiler's coverage on unseen shapes and complete graphs needs its own measure.
- **Expert-kernel refinement** answers a separate question. If needed, fork the same frozen compiler into CCA with and without a pinned expert corpus for equal continuation budgets. Keep the source set and its relationship to the evaluation workloads public in the eventual report.

The compiler optimizes two representative ResNet-50 blocks against qualified cycle baselines while preserving the component performance floors. The block grades and frozen ResNet-50 run both require observed Gemmini compute within the measured invocation. The configured frozen evaluation uses the 89-case paper panel and a separate whole ResNet-50 capture. The paper protocol also calls for TinyLlama prefill and stateful decode, and each declared SmolVLA phase once its numerical contract is qualified. Publish paired timing coverage by family and account for unsupported phases or timeouts. Give a geometric mean over the common passing cohort alongside the full-case denominator. Report output quality versus the floating model beside compiler correctness. [Gemmini application declarations](../../spec/app.py)

If the main comparison moves, run one short, matched optimization continuation with the full toolkit enabled versus disabled from the same functional compiler. Use direct convolution, shared projection and a connected model block in the same continuation. Add a narrower schedule-only or library-only follow-up only when the joint result leaves a specific claim unresolved. Tool-use logs and pass and schedule receipts help explain the result.

## Launch criteria

1. Qualify the same raw MLIR input and neutral RV64 submission boundary with a known compiler on both native and assisted evaluator paths. Confirm exact outputs, observed offload, scope and timing for a component and a mixed graph. The pinned LLVM install provides native MLIR tools and C++ headers. Use those for the native qualification.
2. Test isolation from inside each author and compiler sandbox. Verify that EL1 receives only its public hardware inputs and tests. Verify that EL2 and EL3 cannot reach EL4 facilities by changing a plan, importing an internal module, or asking a broker to open a private artifact.
3. Show one working agent call and artifact for each EL4 capability, including a checked schedule lowered to commands and an applied library transform on placed MLIR. Use a small two-lane candidate trial to verify seed reuse, correct promotion and delayed held-out evaluation.
4. Start with one paired repeat of EL1 and EL4 to confirm the contrast runs end to end. Count it toward the balanced four-condition matrix when the inputs, budget, tools, and evaluation protocol stay identical to those in the main study.

Use `--repeat 0 --only EL1` and `--repeat 0 --only EL4` with the same paper study, receipt and output directory. Use the same selectors with `--evaluate-frozen` after authoring closes.
