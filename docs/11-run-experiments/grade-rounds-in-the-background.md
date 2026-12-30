# Grade rounds in the background

By default an author waits for the **grade of a round** before it starts the next one. After this page you can let the author continue while a snapshot is graded, and bound how far it runs ahead.

## The settings

```yaml
grader:
  background: true
  lanes: 2
  ahead: 1
```

| Key | Default | Meaning |
|---|---|---|
| `background` | `false` | Grade the snapshot of a round while the next round runs |
| `lanes` | 2 | Grades that run at once. Later ones queue, the newest snapshot first |
| `ahead` | 1 | Rounds the author may run past the last decided round |

Background grading needs snapshots, which are on by default: a grade cannot run on a workspace that is being edited.

## Decisions stay in order

Decisions are the same as with blocking grades. Before round `k` starts, every round up to `k - 1 - ahead` has been graded and decided. When a decision stops the run, the rounds the author ran past it are graded and recorded as `overrun`. They are never part of the result.

A round record keeps both the time its grade finished and the time the author received it ([records of a run](read-the-records-of-a-run.md#when-a-grade-arrived)).

## Shared CPUs

Grades, simulator runs and the author's own checks take their slots from one [CPU pool](../12-output-directories-and-cache/cpu-slots-shared-between-runs.md). `lanes` bounds the number of grades, and the pool bounds the work inside them.

Next: [Bound rounds, time and cost](bound-rounds-time-and-cost.md)
