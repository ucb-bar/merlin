# Compiler experiments

Choose one YAML and one design. Each entry in `configurations` runs once per repeat. Use `with` and `without` to change agent tools. Check the compiler profile and feedback separately. Removing the library tool alone leaves the optimized profile’s source files accessible. [Which tools does each author get?](../../docs/experiments.md)

## Compare compiler levels

| From scratch | 30 minutes, once | 4 hours, three repeats |
|---|---|---|
| EL1 · Native MLIR and LLVM | [Pilot](pilots/el1-native.yaml) | [Full](full/el1-native.yaml) |
| EL2 · Generated compiler framework | [Pilot](pilots/el2-framework.yaml) | [Full](full/el2-framework.yaml) |
| EL3 · RTL facts, replay, scheduling and transformations | [Pilot](pilots/el3-optimizer.yaml) | [Full](full/el3-optimizer.yaml) |
| EL4 · EL3 plus expert analysis | [Pilot](pilots/el4-experts.yaml) | [Full](full/el4-experts.yaml) |

Each author has 15 CPUs. Compare the same repeat across levels before starting the next repeat. The four levels share a grader and score performance as a share of hardware peak. The pilots run each configuration once for quick feedback. Use the full runs to measure repeatability.

For a standalone image or profiled panel, select the design explicitly with `--design` and use an EL2 framework, diagnosis or dispatch study. The compiler starts with an empty lowering and a generated interface. Merlin measures the public panel against its paired baseline and grades the qualification panel after freezing the compiler. Ratios below 1 are slowdowns. These studies measure the declared panel scope, which can exclude host execution. Record the scope and the baseline with every comparison.

## Focused pilots

| Question | Starting compiler | Minutes per configuration |
|---|---|---:|
| [Can the compiler build and run?](pilots/compiler-smoke.yaml) | Fresh | 15 |
| [Do RTL facts and diagnosis help?](pilots/el2-rtl-diagnosis.yaml) Compare with EL2 | Fresh | 30 |
| [Does dispatch exploration help?](pilots/el2-dispatch.yaml) Compare with EL2 plus RTL | Fresh | 30 |
| [Time to 10% fewer cycles](pilots/scheduling-single-shape.yaml) | Generated, one public shape | 30 |
| [Does scheduling generalize?](pilots/scheduling-multi-shape.yaml) | Generated, four public shapes | 30 |
| [Do scheduling and the library reinforce each other?](pilots/transformation-library.yaml) | Generated, four tool combinations | 30 |
| [Does CCA help?](pilots/cca-on-vs-off.yaml) | Frozen EL3 compiler | 10 |
| [Solo](pilots/coordination-solo.yaml), [delegated](pilots/coordination-delegated.yaml) or [specialists](pilots/coordination-specialists.yaml) | Same frozen compiler | 3 |

Use the same `--continue-from RUN COMMIT` for both sides of a frozen comparison. Generated pilots derive PyTorch inputs from M×K×N triples and keep the held-out shapes private. CCA requires a verified `MERLIN_EXPERT_CATALOG`.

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

Remove `--plan` to launch. Use `--evaluate-frozen` after authoring for deferred final grades. The [agent reference](../../src/merlin/agent/README.md) covers continuation and grading.

## Optional historical comparison

To replay the archived paper cases after freezing the compiler, add this top-level setting to a copy of a `compiler`, `team` or `levels` recipe for the archive’s design.

```yaml
historical_comparison: paper
```

Prepare the new study with the original inputs plus `MERLIN_PAPER_FIXTURES` (directory containing `cases.json`), `MERLIN_PAPER_CAPTURES` (directory containing `summary.json`) and the [pinned timing reference](../../tests/integration/designs/gemmini/replay/README.md#rebuild-the-no-reference-timing-comparison) in `MERLIN_PAPER_TIMING_REFERENCE`. These inputs are private to the evaluator. The `paper` tier runs only during frozen evaluation. Without this setting the study requires no paper archive or reference.

## Hardware control

To require the compiler to issue the underlying commands itself, select this study policy.

```yaml
compiler:
  hardware_control: forbidden
```

The default is `allowed`. The preview shows affected IDs under `compiler_use`. Both setup and launch instructions are covered. Neither policy enables reserved or disabled forms. Legacy `exclude_hw_ctrl` booleans remain readable. Specifying both settings is an error.

Copy one recipe to create a study. Its filename supplies the name. Set `output: {root: out/my-study, version: 3}` to choose a location. Runs use a UTC timestamp and version. The [smoke pilot](pilots/compiler-smoke.yaml) also supports Atlas and MX-Gemmini through their own evaluators.
