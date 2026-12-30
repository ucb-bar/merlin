# Read the results of a study

After this page you can find the records of a run and score the **frozen compiler**.

## Follow a revision

```text
author edits ──► snapshot ──► exact outputs ──► device trace ──► cycles
      ▲                            │                 │            │
      └────────────────────────────┴─────────────────┴────────────┘
                                     public feedback

frozen revision ──► held-out inputs ──► independent checks and timing
```

Each revision is judged by the [three questions](../08-compiler-optimizations/README.md#three-questions) of checking an optimization.

## Records of a run

Four records answer most questions. `grant.json` says what this author could access. `checkpoint/state.json` has the calls per round and the grade time. `stages.json` has the deadline and the selected revision. `results.json` holds the results of the study across its runs ([run directories](../12-output-directories-and-cache/README.md)). [Records of a run](read-the-records-of-a-run.md) covers grade times, token counts and what to report.

## Score the compiler

| Score | How it is computed |
|---|---|
| Time | From the opening of authoring to the first correct device execution and to the first qualified improvement |
| Coverage | Numerical cases, offload checks and command rules that one frozen compiler passes |
| Performance | Control cycles divided by treatment cycles per paired, correct case; geometric mean with failures and timeouts |
| Peak score | Ideal matrix cycles divided by whole-program cycles per case; geometric mean within each tier, then across tiers |

Coverage counts the rules that were tested, so report untested rules separately. The peak score measures throughput against the peak of the matrix unit, host time included. It is not the occupancy of the hardware, which only hardware counters give. Keep **modeled cycles** apart from RTL measurements. Before you trust results, check the references. With saved PyTorch outputs, this compares the natural outputs against a tolerance:

```sh
merlin verify "$bundle" --require-unanchored --json "$receipt"
```

`merlin oot sections grade` measures connected blocks of a model, each with its own initial state. Cutting a block out can remove a fusion edge, so for an end-to-end result run a full linked [session](../10-run-programs/run-the-phases-of-a-bundle.md).

Next: [Output directories and cache](../12-output-directories-and-cache/README.md)
