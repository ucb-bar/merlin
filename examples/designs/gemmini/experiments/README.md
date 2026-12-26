# Gemmini experiments

| Example | Purpose |
| --- | --- |
| [Raw matmul](raw-matmul/) | A small integer matrix task for exercising the agent and grading loop |
| [Compiler study](compiler/) | Build an OOT compiler, check correctness and offload, and tune performance on workload families and captured phases |
| [Dense scheduling study](compiler/dense-scheduling.yaml) | Compare EL3 with and without the scheduling broker on development and held-out dense panels |
| [Shared-projection scheduling](compiler/schedule-shared-projections.yaml) | Compare EL3 grants on reusable shared-weight projection schedules |
| [Convolution scheduling](compiler/schedule-convolution.yaml) | Compare EL3 grants on one direct-convolution continuation |
| [Scheduling smoke](compiler/schedule-smoke.yaml) | Check EL4 scheduling and lowering broker access across a storage boundary |
| [Optimization pilot](compiler/optimization-pilot.yaml) | Compare the EL3 dispatch workflow and EL4 compiler tools on convolution and shared projections |
| [Transformation library study](../../../experiments/gemmini-library.yaml) | Compare agents with and without the library's passes, from one generated compiler |
| [Transformation library pilot](compiler/library-study.yaml) | The earlier pilot, in which each agent also wrote the whole lowering |
| [Paper tooling comparison](compiler/paper-study.yaml) | Compare four compiler and tool configurations over three repeats |
| [Replay tools](replay/) | Reproduce selected numerical and compiler checks |

## Derive a development team

From the repository root, inspect the spec and reuse the input locations from a
prepared development study. The doctor and input checks run again. In an environment
with all study inputs bound, omit `--reuse-inputs`.

```sh
SPEC=examples/designs/gemmini/spec
OUT=out/experiments/gemmini/compiler/prepared
merlin agent workflow "$SPEC"
merlin agent prepare "$SPEC" --reuse-inputs "$PREP/prep.json" --out "$OUT"
merlin agent study "$SPEC" --prepared-inputs "$OUT/prep.json" --plan
```

Inspect `workflow.json` under the output directory before launching. The packaged
[development protocol](compiler/development-el3.yaml) derives assignments from
prepared families. The [agent guide](../../../../src/merlin/agent/README.md#derive-the-team-from-the-design-and-public-tests)
explains readiness, integration and performance counters. Adding a new target still
requires a compatible test generator, qualified runner and protocol.

## Prepare a compiler study

[Notebook 02](../../../tutorials/02-experiment-prep.ipynb) generates the design, numerical cases, RTL facts and dispatch catalogs. [Notebook 02c](../../../tutorials/02c-coverage-and-study-handoff.ipynb) checks the development and qualification captures and writes a pinned preflight receipt. The preparation manifest is [compiler/preparation.json](compiler/preparation.json).

```sh
STUDY=examples/designs/gemmini/experiments/compiler/study.json
merlin agent study "$STUDY" --prepared-inputs "$PREP/prep.json" --plan
```

`PREP` is the prepared run directory. The plan command validates its pinned inputs and lists the arms and repeats. Run the same command without `--plan` to start or resume that study. Use [the agent guide](../../../../src/merlin/agent/README.md) to configure grants, grading and run budgets.

The compiler receives a whole placed MLIR module after Merlin applies the repository's shared plan. The target compiler owns conversion, scheduling, target dialect passes, and device code generation. The qualified study uses Merlin's host compiler. Correctness uses independent references. The performance tiers compare versions on the same inputs and engine. [Compiler task](compiler/task.md) · [Grader](compiler/grader/README.md)

The prepared functional corpus, seeded grader draws, and held-out captures serve separate purposes. The ATen screen applies schema, numerical and IR legality filters to the installed registry. Application coverage also traces contractions derived from operators such as convolution through the captured graph. [Derivation and operator screening](../../../../docs/design-derivation.md)

The [dense scheduling study](compiler/dense-scheduling.yaml) keeps
the task, arms, input bindings, and grading stages in one YAML file. See
[scheduling experiments](compiler/scheduling.md) for its preparation and
continuation commands. The [Figure 10 follow-up](../../../experiments/gemmini-scheduling.yaml)
measures wall time to a verified speedup on the paper's matmul shape.

Each YAML study declares its arms, run variants, and stages. The optimization
pilot, library pilot, and paper matrix extend the same evaluator settings.
Prepare a receipt for the chosen YAML. It pins the study, its inherited evaluator
settings, and the prepared inputs. [Shared evaluator](compiler/compiler-study-base.yaml) · [Paper protocol](compiler/paper-comparison.md)

## Run the small experiment

```sh
merlin agent run examples/designs/gemmini/experiments/raw-matmul/run.json --level 1
```

[Notebook 03](../../../tutorials/03-agentic-loop-experiment.ipynb) shows the resulting brief, snapshots and verdicts. Experiments write under [the output layout](../../../../docs/out-layout.md).
