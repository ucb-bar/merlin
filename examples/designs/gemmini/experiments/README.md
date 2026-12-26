# Gemmini experiments

| Example | Purpose |
| --- | --- |
| [Raw matmul](raw-matmul/) | A small integer matrix task for exercising the agent and grading loop |
| [Compiler from the description](compiler-from-spec/) | Write a compiler for whole products, operations and movements from an empty scaffold, then make it fast |
| [Compiler study](compiler/) | Build an OOT compiler, check correctness and offload, and tune performance on workload families and captured phases |
| [Replay tools](replay/) | Reproduce selected numerical and compiler checks |

## Prepare a compiler study

[Notebook 02](../../../tutorials/02-experiment-prep.ipynb) generates the design, numerical cases, RTL facts and dispatch catalogs. [Notebook 02c](../../../tutorials/02c-coverage-and-study-handoff.ipynb) checks the development and qualification captures and writes a pinned preflight receipt. The preparation manifest is [compiler/preparation.json](compiler/preparation.json).

```sh
STUDY=examples/designs/gemmini/experiments/compiler/study.json
merlin agent study "$STUDY" --prepared-inputs "$PREP/prep.json" --plan
```

`PREP` is the prepared run directory. The plan command validates its pinned inputs and lists the arms and repeats. Run the same command without `--plan` to start or resume that study. Use [the agent guide](../../../../src/merlin/agent/README.md) to configure grants, grading and run budgets.

The compiler receives a whole placed MLIR module after Merlin applies the repository's shared plan. The target compiler owns conversion, scheduling, target dialect passes, and device code generation. The qualified study uses Merlin's host compiler. Correctness uses independent references. The performance tiers compare versions on the same inputs and engine. [Compiler task](compiler/task.md) · [Grader](compiler/grader/README.md)

The prepared functional corpus, seeded grader draws, and held-out captures serve separate purposes. The ATen screen applies schema, numerical and IR legality filters to the installed registry. Application coverage also traces contractions derived from operators such as convolution through the captured graph. [Derivation and operator screening](../../../../docs/design-derivation.md)

## Run the small experiment

```sh
merlin agent run examples/designs/gemmini/experiments/raw-matmul/run.json --level 1
```

[Notebook 03](../../../tutorials/03-agentic-loop-experiment.ipynb) shows the resulting brief, snapshots and verdicts. Experiments write under [the output layout](../../../../docs/out-layout.md).
