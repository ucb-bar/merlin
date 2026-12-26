# Agent experiments

Merlin runs an author against an independent grader, snapshots each candidate, and reports its checks and measurements. A study repeats a common task under several tool or feedback grants. A staged run carries a selected compiler from one objective to the next.

## Run an experiment

From the repository root:

```sh
CONFIG=examples/designs/gemmini/experiments/raw-matmul/run.json
merlin agent tools "$CONFIG" --level 1
merlin agent doctor "$CONFIG"
merlin agent run "$CONFIG" --level 1
```

Use `merlin agent study STUDY --plan` to inspect arms and repeats. For a prepared compiler study, add `--prepared-inputs PREP/prep.json` to validate the captures and configuration used to produce the receipt. `merlin agent grade CONFIG COMPILER --out DIR` grades a finished compiler with every tier of a run configuration, without an agent. `merlin agent status RUN_DIR` summarizes a run; `run --resume --run-dir RUN_DIR` continues it. [Agentic-loop notebook](../../../examples/tutorials/03-agentic-loop-experiment.ipynb) · [Gemmini study](../../../examples/designs/gemmini/experiments/)

## Configure the task and grading

Paths in the run configuration resolve relative to that file. The `task` declares the prompt, instructions, optional skills, named paths, and broker-supplied inputs. The `experiment` selects the grant level and optional tool additions or removals. Use `merlin agent levels` and `merlin agent tools CONFIG` to inspect the tools available to each arm.

A grader tier declares its command, working directory and timeout. Keep its working directory outside the candidate workspace. The command can read `MERLIN_LOOP_WORKSPACE` and returns a JSON verdict with `passed`, a summary, and per-check results. Measurements may add metrics and artifacts.

- **Gate tiers** determine candidate correctness during the run.
- **Measure tiers** supply metrics used for comparison and objectives.
- **Advisory tiers** return feedback to the eligible grants.
- **Final tiers** run after selection and can use a distinct evaluation seed and held-out inputs.

The runner snapshots a candidate before grading. It distinguishes grader errors, such as timeouts and malformed verdicts, from a compiler that executed and failed a check. Use the `budget` section to bound rounds, time and optional estimated cost.

## Build a compiler

A compiler experiment uses an OOT workspace and records versions of the graded changes. For `merlin.placed` input, the shared plan in `global-opt/plan.json` controls transformations and placement. The target driver lowers the placed functions, runs the target passes, and generates executable code. [OOT format and grading](../../../docs/oot-repository-format.md)

The `oot` configuration selects the target, compiler flavor, dialect levels and input boundary. `oot.design_input` names the spec from `task.paths`. `oot.accepts` can supply starting interface dispatch forms. In a design with block-scaled products the compiler also has to support their tiles, all of them or those that `oot.tile_mappings` names. `oot.isa_operations` lists the operations of the ISA behind `dispatch_operation`. See the [compiler run configuration](../../../examples/designs/gemmini/experiments/compiler/run.json) for a complete example.

## Stages

A staged experiment can establish correctness, optimize an objective, and qualify whole captured phases. Every stage uses its declared tiers and can seed its starting workspace from a selected version. Use the same inputs, engine and toolchain for each pair of performance measurements. The [Gemmini grader](../../../examples/designs/gemmini/experiments/compiler/grader/README.md) shows how offload and numerical checks accompany the performance tiers.

### Background grading

Set `grader.background` for snapshotted grading while the author continues. `grader.lanes` bounds concurrent grading and `grader.ahead` bounds speculative rounds. The shared [CPU pool](../../../docs/cpu-pool.md) coordinates grades, simulator runs and author self-checks.

## Inspect a run

`run.json` records the resolved configuration. Under `rounds/<n>/`, inspect the brief, agent turn, snapshot, and verdict. Compiler experiments also write a version history in `oot.git`. The final verdict and summary identify the selected result. [Output layout](../../../docs/out-layout.md)

The [Codex adapter](codex/README.md) describes turn execution. Tool and role prompts under `prompts/` ship with the experiment runtime.
