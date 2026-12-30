# Start tuning before all checks pass

A compiler seldom **passes every check** at once. After this page you can let specialists tune the families that already work while the lead repairs the rest, and say what such early work may and may not decide.

## The setting

In the packaged protocol [team.yaml](../../src/merlin/agent/experiments/defaults/team.yaml) the first stage borrows the specialists of the team stage that follows it:

```yaml
stages:
  functional:
    early_tuning: true
    early_budget: {max_rounds: 2, round_timeout_s: 420}
    experiment: {feedback_level: profile}
```

Early tuning needs the `development` tool and performance feedback. Specialists start while the lead still works only with [background grading](grade-rounds-in-the-background.md) and at least two author slots. `early_budget` bounds the turns of each early specialist.

While a round is still being graded, the `development_status` tool and the next brief show the lead which public cases of that round already pass, with their provisional timings. Final tiers stay private.

## When a specialist starts

Each family has a list of gates it needs, `readiness` in `workflow.json` ([Derive a team from a design](derive-a-team-from-a-design.md)). A specialist starts on a snapshot of the lead when:

- no round of the lead has an audit violation or a grader error,
- every gate the family shares with others has passed on that same snapshot, and
- its own gate has passed, or one public device case of its own gate has.

In the last case the specialist checks that one case after each edit. The same execution gives its score, one million divided by **modeled cycles**, and a timing that is incomplete cannot win. A sweep that tests several families together never admits a specialist. It stays a gate for promotion.

The lead keeps repairing in the meantime. If only one author can run, the repair happens first and the specialists start from its settled gates.

## What early work decides

Nothing by itself. Only a repair that passes every gate of the stage can advance. Each proposal of a specialist is then [merged](merge-parallel-compiler-changes.md) onto the repaired compiler and both trees are graded on the same measures. A proposal is accepted when it improves its own measure, loses no check and no timing, and slows no single timed case by more than 1%. Families accepted earlier are protected in the same way.

## Records

| Record | Content |
|---|---|
| `rounds/NNN/passing/` | One file per verified execution of a public case |
| `rounds/NNN/readiness/` | One file per completed gate |
| `concurrent.workers` in `stages.json` | Per family: round, digest, the time its gates completed, `start_delay_s` |
| `recovery` in `stages.json` | The base, the missing gates per family and the decision on each proposal |
| `recovery/comparisons/<family>/` | The two grades behind each decision |

`start_delay_s` is the time from readiness to the first turn, queueing and process start included.

Next: [Merge parallel compiler changes](merge-parallel-compiler-changes.md)
