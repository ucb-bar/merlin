# Agent experiments

This package runs an AI coding agent as the author of a compiler and grades what it writes. An independent grader judges a snapshot of every round, and a study repeats one task under several sets of tools and feedback. The [experiments guide](../../../docs/11-run-experiments/README.md) explains how to use it, and the [study files](../../../examples/experiments/README.md) are ready to run.

## Entry points

Preview a study. Nothing is launched:

```sh
merlin agent describe examples/experiments/pilots/compiler-smoke.yaml --design gemmini
```

Pin the inputs, then list the runs or launch them ([Write and launch a study](../../../docs/11-run-experiments/write-and-launch-a-study.md)):

```sh
prep=$(merlin agent prepare "$study" --design gemmini --input NAME=PATH)
merlin agent study "$study" --design gemmini --prepared-inputs "$prep" --plan
```

Run one configuration from Python. The docstring of [config.py](config.py) describes the file:

```python
from pathlib import Path
from merlin.agent import Architect, load_config

result = Architect(load_config(Path("run.json"))).run()
print(result.grant.id, result.reason.value, result.converged)
```

`merlin agent --help` lists the other commands, among them `doctor`, `status`, `activity` and `final`.

## Layout

| Path | Holds |
|---|---|
| [config.py](config.py) | The run file: task, grader tiers, budget, objective |
| [architect.py](architect.py) | One run: rounds of brief, turn, snapshot, grade and decision |
| [loops/](loops/), [nodes/steps/](nodes/steps/) | The loops and the steps they are made of |
| [nodes/tools/](nodes/tools/) | The tools an experiment level grants, and the broker that checks each call |
| [experiments/](experiments/) | The levels EL1 to EL4 and the packaged protocols behind the study files |
| [study.py](study.py), [stages.py](stages.py) | A study of several runs, and a run in stages |
| [workflow.py](workflow.py), [early.py](early.py), [recovery.py](recovery.py), [team.py](team.py) | Teams: deriving specialists, early tuning, merging changes |
| [telemetry.py](telemetry.py), [activity.py](activity.py) | Summaries of a run and of a grade |
| [codex/](codex/README.md) | One turn of the agent runtime, with its sandbox |
| [prompts/](prompts/) | The role, turn and tool prompts, shipped with the package |

## Where to read on

| Topic | Page |
|---|---|
| Grader tiers, background grading, budgets | [Configure the grading tiers](../../../docs/11-run-experiments/configure-the-grading-tiers.md), [Grade rounds in the background](../../../docs/11-run-experiments/grade-rounds-in-the-background.md), [Bound rounds, time and cost](../../../docs/11-run-experiments/bound-rounds-time-and-cost.md) |
| What an author may read | [Choose a compiler profile](../../../docs/11-run-experiments/choose-a-compiler-profile.md) |
| Stages and teams | [Run a compiler through stages](../../../docs/11-run-experiments/run-a-compiler-through-stages.md), [Derive a team from a design](../../../docs/11-run-experiments/derive-a-team-from-a-design.md), [Merge parallel compiler changes](../../../docs/11-run-experiments/merge-parallel-compiler-changes.md) |
| A failed grade | [Triage a failed grade](../../../docs/11-run-experiments/triage-a-failed-grade.md) |
| Records of a run | [Read the records of a run](../../../docs/11-run-experiments/read-the-records-of-a-run.md), [Export the activity of a grade](../../../docs/11-run-experiments/export-the-activity-of-a-grade.md) |
| Output directories | [Output directories and cache](../../../docs/12-output-directories-and-cache/README.md) |
