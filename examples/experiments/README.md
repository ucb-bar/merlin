# Compiler experiments

Pick **one YAML** and a design. Each file gives the starting compiler, comparison arms, CPU limit, authoring time per arm, repeats and output version. A repeat starts a new author. Grading can finish after the authoring clock stops.

## Hardware control

The ISA labels every launch and setup command belonging to a hardware sequencer with ``hw_ctrl``.
The design sets its default compiler permissions. To exclude hardware-controlled instructions
in every arm, add one top-level setting to the study.

```yaml
exclude_hw_ctrl: true
```

Omitting this setting keeps the design restrictions. Setting it to false cannot re-enable a
forbidden instruction. This leaves ordinary software loops and primitive commands available.
Inspect ``compiler_use`` in ``merlin agent describe`` for the controlled, permitted and forbidden
instruction IDs. A permitted instruction must still satisfy its operand and availability rules.

## Full studies

### Compare compiler levels

Choose a single level. Each file runs three independent repeats from scratch with the same task, workload panels, grader, 15 CPUs and four hours per repeat. The score measures the share of hardware peak. Running all four files produces twelve runs. To interleave the levels, run the same repeat index for each file before advancing to the next index.

| Study | Compiler and tools |
|---|---|
| [EL1 · Native](full/el1-native.yaml) | Upstream MLIR and LLVM, no Merlin broker tools |
| [EL2 · Framework](full/el2-framework.yaml) | Generated dialect, placed IR, frontend and host runtime |
| [EL3 · RTL diagnosis](full/el3-rtl-diagnosis.yaml) | EL2 plus CIRCT facts and bottleneck diagnosis, with CCA disabled |
| [EL4 · Optimization tools](full/el4-optimization-tools.yaml) | Scheduling, library feedback, development replay and CCA with a verified expert catalog |

### Develop a compiler or compare team policies

These studies measure speedup against a qualified baseline. For example, el3-no-cca runs one staged development trial. Use el3-rtl-diagnosis for the matched comparison above.

All start from a fresh scaffold with 15 CPUs and four hours **per arm per repeat**. The compiler-panel evaluator currently runs on Gemmini.

| File | Question | Runs |
|---|---|---:|
| [el3-no-cca](full/el3-no-cca.yaml) | How well does a fresh compiler do without expert kernels? | 1 |
| [el3-team-no-cca](full/el3-team-no-cca.yaml) | What can a team do when it can tune passing families early? | 1 |
| [el3-fixed-allocation](full/el3-fixed-allocation.yaml) and [el3-adaptive-allocation](full/el3-adaptive-allocation.yaml) | With up to three authors, does reassigning work help? | 1 each |
| [el3-add-tools](full/el3-add-tools.yaml) | What changes as we add scheduling, transformations, then expert access? | 4 |

The level number selects a base set of tools. Each arm can add or remove tools and select a compiler environment. For example, `{level: 3, without: [cca]}` removes expert access. Logs abbreviate this as `EL3-cca`. The levels use the current compiler infrastructure. Historical paper numbers require a separate comparison.

## Focused pilots

| File | Start and comparison | Minutes per arm | Runs |
|---|---|---:|---:|
| [compiler-smoke](pilots/compiler-smoke.yaml) | Fresh compiler, public checks, separate final cases | 15 | 1 |
| [coordination-solo](pilots/coordination-solo.yaml), [coordination-delegated](pilots/coordination-delegated.yaml), [coordination-specialists](pilots/coordination-specialists.yaml) | Same frozen compiler with one author, two helpers or two independent authors | 3 | 1 each |
| [cca-on-vs-off](pilots/cca-on-vs-off.yaml) | Same frozen compiler with and without expert access | 10 | 2 |
| [scheduling-single-shape](pilots/scheduling-single-shape.yaml) | Generated compiler, time to a 10% cycle reduction on one shape | 30 | 6 |
| [scheduling-multi-shape](pilots/scheduling-multi-shape.yaml) | Generated compiler, scheduling access across several shapes | 30 | 12 |
| [transformation-library](pilots/transformation-library.yaml) | Generated compiler, transformation library access | 40 | 6 |

A generated seed measures improvement to an existing compiler. Development and held-out matrix products are listed as M×K×N. A frozen pilot requires `--continue-from RUN COMMIT` at launch. Keep that pair fixed across the comparison. CCA requires a verified `MERLIN_EXPERT_CATALOG` during preparation.

## Preview, prepare and launch

Run these commands from the repository root. The preview expands the exact settings without starting agents. The smoke study also accepts `--design atlas` and `--design mx_gemmini`. Their simulator manifests specify different evaluator interfaces. Compare arms within one design and evaluator.

```sh
study=examples/experiments/full/el3-team-no-cca.yaml
merlin agent describe "$study" --design gemmini
```

Add `--expanded` to see the full grading commands and input roles under `preparation`. Supply these with environment variables, repeated `--input NAME=PATH` options, or `--reuse-inputs` with a previous receipt. Preparation validates and pins the inputs again.

```sh
prep=$(merlin agent prepare "$study" --design gemmini --reuse-inputs "$PREVIOUS_PREP")
merlin agent study "$study" --design gemmini --prepared-inputs "$prep" --plan
```

Remove `--plan` to launch. The default output is `out/experiments/<design>/<study>/runs/<UTC>-<study>-v2/`. Set `output: {root: out/my-study, version: 3}` to choose another root and version. The preparation receipt binds the selected design, study, defaults, prompt and inputs.

To define a study, copy the closest YAML and change its controls. The filename becomes the study name. The [task](../../src/merlin/agent/prompts/turns/compiler.md), [evaluator selection](../../src/merlin/agent/experiments/recipes.py) and grading commands are shared. A missing evaluator stops preparation. The [agent guide](../../src/merlin/agent/README.md) explains how the broker and grader isolate each arm.
