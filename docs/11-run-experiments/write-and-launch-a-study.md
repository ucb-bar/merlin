# Write and launch a study

A study is a YAML file that lists the configurations to compare, the **budget** and the inputs. After this page you can read one, preview it and launch it.

## Read a study file

The pilot (a short study) [scheduling-multi-shape.yaml](../../examples/experiments/pilots/scheduling-multi-shape.yaml) compares two authors that differ in one tool:

```yaml
start: generated
development:
  - matmul:16x2048x2048
  - matmul:24x256x259
held_out:
  - matmul:16x1985x1792
  - matmul:31x257x231
configurations:
  - {level: 2, feedback_level: performance}
  - {level: 2, feedback_level: performance, with: [schedule]}
cpu_budget: 15
authoring_seconds: 1800
```

The second configuration is the first plus the `schedule` tool. Both authors tune the same generated compiler on the development shapes. The held-out shapes are graded after the compiler is frozen.

## Preview

Preview a study before you launch an agent (output shortened to the configurations):

```console
$ merlin agent describe examples/experiments/pilots/scheduling-multi-shape.yaml --design gemmini
  "configurations": [
    {"id": "EL2@performance", "tools": ["design", "frontend", "oot"], ...},
    {"id": "EL2+schedule@performance", "tools": ["design", "frontend", "oot", "schedule"], ...}]
```

The `id` is how a run names what its author received: the level, then `+tool` or `-tool` for each change, then `@` and the feedback level, then `~` and each feedback treatment, as in `EL3@performance~unused-tools`. A treatment adds lines to what the author is told between rounds. `grant.json` in the run directory lists the exact tools, so compare two runs by their grants, not by their level names.

## Prepare and launch

Preparation pins the inputs and writes a receipt that the study command takes:

```sh
study=examples/experiments/pilots/el3-optimizer.yaml
prep=$(merlin agent prepare "$study" --design gemmini --input NAME=PATH)
merlin agent study "$study" --design gemmini --prepared-inputs "$prep" --plan
```

`--plan` checks the study and lists its runs without starting an agent. Remove it to launch. After authoring has stopped, `--evaluate-frozen` grades the promoted revisions on the **held-out inputs**. The [study guide](../../examples/experiments/README.md) lists all study files. [Configure the grading tiers](configure-the-grading-tiers.md) and [Triage a failed grade](triage-a-failed-grade.md) cover grading and recovery.

Next: [Choose a compiler profile](choose-a-compiler-profile.md)
