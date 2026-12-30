# Run a compiler through stages

A **staged run** carries one compiler from an easier goal to a harder one: first correct, then fast, then whole models. After this page you can read the `stages` list of a run and find what each stage left behind.

## A stage list

Everything outside `stages` is the base of every stage. A stage picks its tiers from `grader.tiers` by name and overrides the rest:

```yaml
stages:
  - {name: functional, tiers: [format, probe], budget: {max_rounds: 6}}
  - name: performance
    tiers: [format, probe, perf]
    objective: {tier: perf, metric: speedup, min_gain: 0.02}
    arms: 3
  - {name: full-model, tiers: [format, probe, perf, whole-model], objective: {tier: perf}}
```

The gates of a stage must include the gates of every earlier stage, so what an earlier stage achieved cannot be lost later. A stage without an `objective` stops as soon as its gates pass. With an objective, a [measure tier](configure-the-grading-tiers.md#four-kinds-of-tier) scores every passing round and the stage keeps the best one.

## How a stage runs

1. `arms` authors start in parallel, each from the compiler the last stage selected.
2. The best version of every arm and the starting compiler are graded together, on the same programs and against the same baseline. The winner is the best one that passes every gate.
3. With several arms, one more author may combine what the others found. Its result replaces the winner only if it passes every gate and scores higher by `min_gain`.
4. The result is tagged with the name of the stage in `oot.git` and seeds the next stage.

Compare two speed measurements only when inputs, engine and toolchain are the same. The docstring of [stages.py](../../src/merlin/agent/stages.py) describes every stage field, including `confirm` tiers and the `repair` run.

## What a staged run writes

```text
<run>/stages.json                         state and report of the stages
<run>/oot.git                             the selected compilers, one tag per stage
<run>/stages/<stage>/gen-<g>/arm-<k>/     one author's run directory
<run>/stages/<stage>/grades/              selection verdicts by commit
```

Run one stage, or continue an interrupted run:

```sh
merlin agent run "$CONFIG" --stage performance
merlin agent run "$CONFIG" --resume
```

`--resume` skips the stages and arms that finished.

Next: [Derive a team from a design](derive-a-team-from-a-design.md)
