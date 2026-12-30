# Configure the grading tiers

A **grader** is a list of tiers. Each tier is a command that judges a snapshot of the author's workspace and prints a verdict. After this page you can write a tier, choose its kind and run independent tiers side by side.

## A tier

```yaml
grader:
  tiers:
    - {name: public, argv: ["{python}", grade.py], cwd: grader, timeout_s: 600}
    - {name: speed, argv: ["{python}", time.py], cwd: grader, measure: true}
```

`cwd` must lie outside the author's workspace, or the configuration is refused. `{python}` becomes the interpreter that runs Merlin, with Merlin's sources on `PYTHONPATH`. The command reads the directory to grade from `MERLIN_LOOP_WORKSPACE` and prints one JSON object:

```json
{"passed": false, "summary": "1 of 2 checks failed",
 "checks": [{"name": "rounding", "passed": false, "detail": "row 3 differs"}]}
```

A verdict may add `metrics` (an object) and `artifacts`. The docstring of [grade.py](../../src/merlin/agent/nodes/steps/grade.py) lists the other variables a tier sees.

## Four kinds of tier

| Kind | Key | When it runs | What it decides |
|---|---|---|---|
| Gate | none | Every round, in order, until one fails | Whether the round passed |
| Measure | `measure: true` | After the gates, only when all passed | The score of an `objective` |
| Advisory | `advisory: true` | Every round, even after a failed gate | Nothing. Its result is shown to the author |
| Final | `final: true` | Once, after the run has stopped | Nothing. The author never sees it |

A final tier can use its own evaluation seed (`eval.seed`) and held-out inputs. In the packaged protocol [panel.yaml](../../src/merlin/agent/experiments/defaults/panel.yaml), the gates `functional-panel`, `offload` and `rtl-checks` come before the measure tier `dense-speed`, and `model-heldout` is a final tier.

## Grader errors

Merlin snapshots the workspace before it grades. A tier that crashes, exceeds `timeout_s` or prints no verdict is a grader error. It is recorded apart from a failed check, because it says nothing about the compiler.

## Tiers side by side

Gates that follow each other and share a `gate_group` all run, even when one of them fails, so the author gets every finding of the group at once:

```yaml
grader:
  parallel_gates: 8
  parallel_measures: 4
  tiers:
    functional-panel: {gate_group: correctness}
    offload: {gate_group: correctness}
```

`parallel_gates` runs the gates of one group at the same time, each on its own copy of the snapshot. Results keep the declared order. A failed group stops the later groups and the measure tiers. `parallel_measures` does the same for measure tiers. This fragment comes from [full.yaml](../../src/merlin/agent/experiments/defaults/full.yaml), a packaged protocol, where the keys patch tiers that its parent file declares by name.

Next: [Grade rounds in the background](grade-rounds-in-the-background.md)
