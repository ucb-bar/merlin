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

## Pick the comparison

| Question | Hold fixed | Change |
|---|---|---|
| Does the scaffold help? | Fresh start and grader | EL1 → EL2 |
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
| `state.json` | Calls per round, snapshot digest and grade time |
| `stages.json` | Deadline, transitions and selected revision |
| `utilization.jsonl` | Local CPU time, reservations and queue samples when enabled |

## Score the compiler

- **Time** starts when authoring opens. Record the first correct device execution and first qualified improvement. Separate grades received after the deadline.
- **Coverage** uses one frozen compiler. In the Gemmini comparison, 72 numerical cases, 28 layer forms, four offload checks and nine command rules on seven probes give 167 common checks. Seven additional pass comparisons depend on declared passes. Report untested rules separately.
- **Performance** uses paired, correct runs with complete timing. Divide control cycles by treatment cycles per case. Report the geometric mean alongside the paired count, failures and timeouts. Keep modeled cycles separate from RTL or hardware measurements.

Earlier runs used different EL numbers. Read their recorded grants before comparing them. The [runner reference](../src/merlin/agent/README.md) covers grading and recovery.
