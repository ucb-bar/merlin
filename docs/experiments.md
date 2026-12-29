# Comparing compiler authors

Use **EL3** to build a compiler from the specification and measurements. Run **EL4** on the same inputs to measure what the author gains from expert code. The evaluator keeps reference outputs and held-out programs private.

| Available to the author | EL1 | EL2 | EL3 | EL4 |
|---|:---:|:---:|:---:|:---:|
| Specification, public tests, MLIR and LLVM | ✓ | ✓ | ✓ | ✓ |
| Correctness feedback and modeled cycles | ✓ | ✓ | ✓ | ✓ |
| Generated ISA dialect and xDSL scaffold | | ✓ | ✓ | ✓ |
| Frontend, placement and host compilation | | ✓ | ✓ | ✓ |
| CIRCT facts and bottleneck diagnosis | | | ✓ | ✓ |
| Dispatch exploration, lowering and replay | | | ✓ | ✓ |
| Schedule inspection and legality checks | | | ✓ | ✓ |
| Transformation catalog and pass recommendations | | | ✓ | ✓ |
| Expert lifting and comparison through CCA | | | | ✓ |

In the [fresh studies](../examples/experiments/README.md#compare-compiler-levels), the author writes the target lowering from scratch. In EL1 the author supplies an executable compiler driver. In EL2 through EL4 the author implements conversion passes in a generated repository. All four exclude hardware-controlled loops.

EL1 and EL2 share a driver loop, public workloads, grading gates and authoring budget. EL2 also gets the frontend, host path and a self-test tool. Use this comparison for the cost of building a working compiler. To measure one optimization, start both authors from the same qualified compiler and vary one grant.

The level studies score dense contractions, model blocks and every timing family in the prepared public panel. Preparation checks the family names against the private scoring panel and records them in `workflow.json`. Adding a family needs a public witness and a scored case. The full functional roster runs after freeze, separate from the shorter development checks.

For a fresh compiler with the development tool, add `--refresh-dispatch` to `merlin agent prepare`. Use a new output directory. This rebuilds both CPU-checked catalogs from the initial backend settings, the public model and the public timing bundle. Preparation rejects stale program lists, changed design or compiler sources and incompatible backend forms. In `development_choices`, inspect `component_covers` to see how much of the search was listed. Use `page` to reach later alternatives. [Dispatch selection](dispatch-selection.md) explains the counts and replay controls.

## Pick the comparison

| Question | Hold fixed | Change |
|---|---|---|
| Does the compiler framework help? | Fresh start and grader | EL1 → EL2 |
| Does the optimization framework help? | Generated ISA and host path | EL2 → EL3 |
| Do RTL facts and diagnosis help? | EL2 | [Add CIRCT and diagnosis](../examples/experiments/pilots/el2-rtl-diagnosis.yaml) |
| Does schedule inspection help? | Same generated compiler | [Enable the scheduling tool](../examples/experiments/pilots/scheduling-multi-shape.yaml) |
| Does the library help? | Same compiler and schedule access | [Expose passes, catalog and suggestions](../examples/experiments/pilots/transformation-library.yaml) |
| Does an expert help? | EL3 optimizer | EL4 from scratch or [paired frozen seed](../examples/experiments/pilots/cca-on-vs-off.yaml) |

The scheduling pilot measures access to the agent interface. Both compilers already have a scheduler. The library pilot crosses schedule access with access to the library, including its suggestions. Compare the two library settings at each fixed scheduling setting. Neither experiment measures compiler construction time.

## Follow a revision

```text
author edits ──► snapshot ──► exact outputs ──► device trace ──► cycles
      ▲                            │                 │            │
      └────────────────────────────┴─────────────────┴────────────┘
                                     public feedback

frozen revision ──► unseen inputs ──► independent checks and timing
```

For a shared weight, check both outputs, count executed loads and compare cycles on the same inputs. A schedule proposal alone establishes none of these. See the [worked example](compiler-optimization.md).

| Record | What to read |
|---|---|
| `prep.json` | Design, prompts and input hashes |
| `grant.json` | What this author could access |
| `checkpoint/state.json` | Calls per round, snapshot digest and grade time |
| `rounds/*/author/attempt-*/meter.json` | Lead response counters when a session can be matched |
| `stages.json` | Deadline, transitions and selected revision |
| `utilization.jsonl` | Local CPU time, reservations and queue samples when enabled |

Count input plus output once. Cached input and reasoning are subsets. A reconciled meter means the recorded responses sum to the observed counter change. An interrupted request may have unreported work. Keep the worker completeness flag separate and leave missing readings unknown.

## Score the compiler

- **Time** starts when authoring opens. Record the first correct device execution and first qualified improvement. Separate grades received after the deadline. For background grades, compare `grader_finished_at` with `graded_at` to measure the wait before the loop collected the result. Reused grades name their source round in `same_as`.
- **Coverage** uses one frozen compiler. In the Gemmini comparison, 72 numerical cases, 28 layer forms, four offload checks and nine command rules on seven probes give 167 common checks. Seven additional pass comparisons depend on declared passes. Report untested rules separately.
- **Performance** uses paired, correct runs with complete timing. Divide control cycles by treatment cycles per case. Report the geometric mean alongside the paired count, failures and timeouts. Keep modeled cycles separate from RTL or hardware measurements.

Earlier runs used different EL numbers. Read their recorded grants before comparing them. The [runner reference](../src/merlin/agent/README.md) covers grading and recovery.
