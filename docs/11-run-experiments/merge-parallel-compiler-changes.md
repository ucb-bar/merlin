# Merge parallel compiler changes

Each author edits an isolated compiler. Merlin tests a proposal on the compiler it would produce after merging. Only an independent grade can promote that compiler.

## Parallel grading

With `allocation: adaptive`, Merlin tries compatible edits together while an earlier decision is pending.

```text
accepted S ── apply A ──► S+A ────── grade A ──────────► first decision
                           │
                           ├─ B conflicts ──► defer B
                           └─ C applies ────► grade S+A+C in parallel
                                                │
                  A passes ─────────────────────┤ compare S+A+C with S+A
                  A loses ──────────────────────┘ discard that score and retry C on S
```

A deferred change gets another merge attempt when the pending chain settles. A failed merge consumes no simulator slot. In fixed allocation, proposals start from the accepted tree and need a new grade whenever that tree advances.

**Adaptive grading** gives an unmeasured family a first attempt, then considers repairs and measured savings per grader second. Savings use the accepted compiler's application frequencies. Comparisons require the same cases, engine build, workload digest and invocation protocol. Waiting increases priority and repeated rebases reduce it.

If a later revision descends from an earlier one, matches its scores and improves at least one case without slowing another, Merlin tries it first. The earlier revision remains available until the newer one lands.

`integration_lanes` caps concurrent grades. A completion wakes the controller. With a busy CPU pool, the adaptive queue drains to one grade. With spare CPUs it can start another, up to the cap. At most two waves of decisions can be pending. Under contention the CPU pool aims to give integration two of every five grading slots. Either group can use all idle slots.

Read `team.proposals` in `stages.json`. Each attempt identifies its parent, combined commit, grading time and decision wait. `superseded_grade_seconds` sums elapsed time across stale grades, which can overlap.

## How a proposal ends

Each proposal ends with a status and a reason, stored under `team.proposals` of the generation in `stages.json`:

| Status | Reason |
|---|---|
| `accepted` | The combined compiler passed every gate and improved an assigned measure by `objective.min_gain` |
| `rejected` | A gate failed, a performance floor was missed, or a measure that was verified before fell by more than 1% |
| `discarded` | The assigned measures did not improve |
| `overlap` | The edits touch the same lines as an accepted change, or files another specialist owns |
| `repairable` | A net saving came with a case regression. The accepted compiler stays in place |
| `duplicate` | An identical tree already received a decision against this parent and objective |
| `superseded` | A descendant of this proposal already landed |
| `incomplete` | A grader error |

With `keep_verified_improvements: true`, a proposal is also rejected when a single timed case becomes more than 1% slower or loses a passing check.

## Overlapping edits

Merlin merges `global-opt/heuristics/knobs.json` by parameter name. Each declaration and its selected value form one edit. Two authors can add separate parameters on the same line. Divergent changes to the same parameter go back to the lead, even if the authors edited different lines.

With `reconcile_rounds`, one integration author at a time reviews conflicts and measured regressions. Each adaptive turn starts from the latest accepted compiler and uses the same deadline. Specialists get the current revision and their own regression details. Each repair goes through the ordinary merge and grading queue.

## Independent xDSL passes

Keep each rewrite in its own `dialect/transforms/passes/<module>/` package. Expose `run(text)` or `run_with_context(text, context)` in `__init__.py` and put the registration in the adjacent `pass.json`.

```json
{"name": "simplify-addresses", "after": "isa", "order": 10}
```

Use a dialect level in the compiler's manifest. The driver runs explicitly listed passes first at each level, then registered packages by order and module name. The grader checks the same order against the compile record. Duplicate names are invalid.

For an alternative conversion, add `rules/<name>.py` inside the conversion directory. Its `try_convert(text, context)` returns the complete next IR or `None`. The driver tries modules in name order and uses the existing conversion if all decline.

## What counts as held out

Check `exposure` in the prepared `workflow.json`. Timing feedback, objective replays and confirmation checks can all refer to cases used in selection. The final functional sweep includes the selected subset. Compare `additional_count` with `additional_same_interface` and `missing_interface_digests` before counting extra cases. Different IR files can still exercise the same geometry.

Use saved prompts, briefs and tool transcripts to audit what authors saw. Historical comparisons run only after the compiler is frozen.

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

[Reuse simulations within a run](reuse-simulations-within-a-run.md)
