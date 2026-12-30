# Compiler experiments

Choose one YAML and one design. Each entry in `configurations` runs once per repeat. Use `with` and `without` to change agent tools. Check the **compiler profile** and feedback separately. Removing the library tool alone leaves the optimized profile’s source files accessible. [Which tools does each author get?](../../docs/11-run-experiments/README.md)

## Compare compiler levels

The experiment levels EL1 to EL4 are [defined in the experiments guide](../../docs/11-run-experiments/README.md#experiment-levels).

| From scratch | 30 minutes, once | 4 hours, three repeats |
|---|---|---|
| EL1 · Native MLIR and LLVM | [Pilot](pilots/el1-native.yaml) | [Full](full/el1-native.yaml) |
| EL2 · Generated compiler framework | [Pilot](pilots/el2-framework.yaml) | [Full](full/el2-framework.yaml) |
| EL3 · RTL facts, replay, scheduling and transformations | [Pilot](pilots/el3-optimizer.yaml) | [Full](full/el3-optimizer.yaml) |
| EL4 · EL3 plus expert analysis | [Pilot](pilots/el4-experts.yaml) | [Full](full/el4-experts.yaml) |

`cpu_budget: 15` in each file gives an author 15 CPUs. Compare the same repeat across levels before starting the next repeat. The four levels share a **grader** and score performance as a share of hardware peak. The pilots run each configuration once for quick feedback. Use the full runs to measure repeatability.

## Focused pilots

| Question | Starting compiler | Minutes per configuration |
|---|---|---:|
| [Can the compiler build and run?](pilots/compiler-smoke.yaml) | Fresh | 15 |
| [Do RTL facts and diagnosis help?](pilots/el2-rtl-diagnosis.yaml) Compare with EL2 | Fresh | 30 |
| [Does dispatch exploration help?](pilots/el2-dispatch.yaml) Compare with EL2 plus RTL | Fresh | 30 |
| [Which performance feedback helps EL3?](pilots/utilization-feedback.yaml) Cycles, nominal utilization or roofline | Fresh | 60 |
| [Which ranking helps an author improve a working compiler?](pilots/feedback-from-seed.yaml) | Same frozen compiler | 15 |
| [Time to 10% fewer cycles](pilots/scheduling-single-shape.yaml) | Generated, one public shape | 30 |
| [Does scheduling generalize?](pilots/scheduling-multi-shape.yaml) | Generated, four public shapes | 30 |
| [Do scheduling and the library reinforce each other?](pilots/transformation-library.yaml) | Generated, four tool combinations | 30 |
| [Does library access improve biased convolution?](pilots/convolution-library.yaml) | Same frozen compiler, one public shape and three withheld variants | 30 |
| [Does CCA help?](pilots/cca-on-vs-off.yaml) | No experts, source only, source with CCA | 30 |
| [Solo](pilots/coordination-solo.yaml), [delegated](pilots/coordination-delegated.yaml) or [specialists](pilots/coordination-specialists.yaml) | Same frozen compiler | 15 |

Use the same `--continue-from RUN COMMIT` for all configurations in a frozen comparison. Generated dense pilots derive PyTorch inputs from M×K×N triples and keep the held-out shapes private. CCA requires a verified `MERLIN_EXPERT_CATALOG`. The three-way pilot also takes `MERLIN_EXPERT_SOURCES`, a licensed source directory with a pinned `provenance.json`. Source and lift must name the same binaries.

The fresh feedback pilot includes the cost of building the compiler. The frozen pilot starts each author with the same dense and readout measurements. Tools, checks, cycle reports and the aggregate score stay fixed within each pilot. Record the first usable timing, time from that grade to a verified improvement, final coverage, held-out cycles and tokens. A run without a usable timing never tested the advice.

Roofline feedback shows both the gap at current demand and the point where reducing one demand would shift the bottleneck. Required traffic can make that point unreachable. Compare elapsed cycles at fixed inputs and warmup even when the percentage of the roofline falls.

## Generate a functionally correct compiler

The [Gemmini functional run](gemmini/functional/README.md) derives its tests from the design and grades correctness and placement without timing. It is a run configuration for `merlin agent run`, not a study.

## Team experiments

These four-hour development studies use a qualified baseline by default. Choose [one staged compiler](full/el3-no-cca.yaml), [early team tuning](full/el3-team-no-cca.yaml), [fixed](full/el3-fixed-allocation.yaml) or [adaptive](full/el3-adaptive-allocation.yaml) specialist assignments. [Incremental tools](full/el3-add-tools.yaml) tests scheduling, library access and CCA in sequence.

## Preview, prepare and launch

```sh
study=examples/experiments/pilots/el3-optimizer.yaml
merlin agent describe "$study" --design gemmini
merlin agent describe "$study" --design gemmini --expanded
```

Supply each required input with `--input NAME=PATH` or reuse the data in a preparation receipt. Merlin validates the inputs again. Reusing inputs leaves a fresh compiler empty.

```sh
prep=$(merlin agent prepare "$study" --design gemmini --reuse-inputs "$PREVIOUS_PREP")
merlin agent study "$study" --design gemmini --prepared-inputs "$prep" --plan
```

For scheduling, library, coordination and [expert refinement](full/expert-refinement.yaml) studies, replace `--plan` with `--qualify-seed` to grade the starting compiler before spending an authoring budget. For a frozen start, also pass `--continue-from RUN COMMIT`. A failed qualification blocks authoring. Compare the timing receipts and compiler identity across configurations.

Remove `--plan` to launch. Use `--evaluate-frozen` after authoring for deferred final grades. The [agent reference](../../src/merlin/agent/README.md) covers continuation and grading.

## Replay of an earlier study

Merlin can run the cases of an earlier Gemmini study against a compiler after it is frozen. The input archive of that study is not distributed with the repository, so this section only works for someone who has the archive.

Add this top-level setting to a copy of a `compiler`, `team` or `levels` recipe.

```yaml
historical_comparison: reference
```

Prepare the study with its usual inputs plus `MERLIN_HISTORICAL_FIXTURES` (the directory with `cases.json`), `MERLIN_HISTORICAL_CAPTURES` (the directory with `summary.json`) and the [pinned timing reference](../../tests/integration/designs/gemmini/replay/README.md#rebuild-the-no-reference-timing-comparison) in `MERLIN_HISTORICAL_TIMING_REFERENCE`. The `historical` tier runs only during frozen evaluation. Without the setting a study needs none of these inputs.

To defer whole-session execution to the FPGA, set `session_evaluation: fpga` and supply the sealed session in `MERLIN_EVALUATION_SESSION`. The frozen evaluation links an executable with an output checker. A successful link says nothing about measured performance. Review the promoted compiler and its workloads with `merlin oot frozen-fpga`. Execution requires a separate evaluator step.

## Hardware control

To require the compiler to issue the underlying commands itself, select this study policy.

```yaml
compiler:
  hardware_control: forbidden
```

The default is `allowed`. The preview shows affected IDs under `compiler_use`. Both setup and launch instructions are covered. Neither policy enables reserved or disabled forms.

## A study of your own

Copy one recipe. Its file name supplies the name of the study.

Set `output: {root: out/my-study, version: 3}` to choose where the runs go. A run directory carries a UTC timestamp and the version.

## Other designs

The [smoke pilot](pilots/compiler-smoke.yaml) also supports Atlas and MX-Gemmini through their own evaluators.
