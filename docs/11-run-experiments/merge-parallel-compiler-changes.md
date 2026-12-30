# Merge parallel compiler changes

In a team stage every author works on its own copy of the compiler. After this page you can say how a change reaches the shared compiler and why one was turned down.

## From a diff to the accepted compiler

```text
accepted tree + diff of one author ──► candidate ──► gates and timings
            + diff of another      ──► candidate ──► gates and timings
                                                          │
                    decide in the order of submission ◄───┘
                        │                    │
                   same base            base has moved
                   compare scores       merge again and grade again
```

A score belongs to one tree. Merlin never adds up scores of different trees: when another change was accepted in the meantime, the candidate is rebuilt on the new compiler and graded again. The accepted commit is what gets promoted.

## How a proposal ends

Each proposal ends with a status and a reason, stored under `team.proposals` of the generation in `stages.json`:

| Status | Reason |
|---|---|
| `accepted` | The combined compiler passed every gate and improved an assigned measure by `objective.min_gain` |
| `rejected` | A gate failed, a performance floor was missed, or a measure that was verified before fell by more than 1% |
| `discarded` | The assigned measures did not improve |
| `overlap` | The edits touch the same lines as an accepted change, or files another specialist owns |
| `incomplete` | A grader error |

With `keep_verified_improvements: true`, a proposal is also rejected when a single timed case becomes more than 1% slower or loses a passing check.

## Overlapping edits

Edits to different places merge without help. When two authors each register a new package under an existing directory in the package map of `pyproject.toml`, both registrations are kept, and `NOTES.md` keeps the notes of both. Every merged tree is still graded. Other overlaps go back to the lead. With `reconcile_rounds`, one more author receives the remaining conflicts as diffs against the current compiler and may resolve them in that many rounds. Its result passes the same gates and comparisons as any proposal.

## The settings

```yaml
stages:
  performance:
    team: true
    specialists: auto
    integration_lanes: 2
    reconcile_rounds: 2
    keep_verified_improvements: true
```

`integration_lanes` is the number of candidates graded at once. A baseline compiler with a build directory that grades write to is graded in one lane, whatever the setting. The fragment is from [team.yaml](../../src/merlin/agent/experiments/defaults/team.yaml).

A specialist with a new kind of work needs a measure tier of its own before it can tune: a role lists the tiers that score it.

Next: [Reuse simulations within a run](reuse-simulations-within-a-run.md)
