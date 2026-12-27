# Shared cache

Run `merlin cache where` to find the cache. The default is `<out root>/cached`.
Set `MERLIN_CACHE` to share it across checkouts. On one filesystem, a run can
hard-link a cached payload. Treat those files as read-only.

| Directory | Contents |
|---|---|
| `objects/` | File contents keyed by digest |
| `weights/`, `bundles/`, `tests/`, `builds/`, `checkouts/` | Entries keyed by their inputs |
| `runs/` | Eligible compiler outcomes on pinned engines |
| `models/`, `uv/`, `pip/`, `ccache/` | Model, package and compiler caches |
| `leases/`, `pins.json` | Active consumers and protected entries |

## What runs again?

A capture depends on the workload, recipe, inputs and frontend. A compiler
outcome also depends on the compiler tree, toolchain and simulator. Interface
grading, final tiers and `--keep` bypass ordinary outcome reuse.

Two compiler edits can produce the same executable. With
`MERLIN_EXECUTION_RECEIPTS` set, a development grader can reuse the pinned
Annotated Spike execution of an identical self-checking ELF. It rechecks the
target, timing window, engine, policy, timeout and grader identities.
Compilation, admission and post-execution checks still run. A timeout suppresses
duplicate attempts for up to an hour and earns no score. Final grading and
`MERLIN_OOT_FRESH=1` force fresh execution.
[Receipt checks](../src/merlin/oot/grading/execution_receipts.py)

## Before an experiment starts

The [disk guard](../src/merlin/common/disk.py) checks the filesystem that will
hold the output. Set these values in the environment or `.env`.

| Setting | Default | Effect |
|---|---:|---|
| `MERLIN_MIN_FREE` | `200G` | Minimum space for a study or capture. Standalone grading caps this floor at `10G`. |
| `MERLIN_CACHE_BUDGET` | `500G` | Collect least recently used, unprotected entries above this size. |
| `MERLIN_IDLE_DAYS` | 30 | Report idle experiments when free space falls below twice the minimum. |

```sh
merlin cache du
merlin cache gc --dry-run --max-size 300G
merlin cache dedupe "$RUN" --dry-run
```

Pin an entry with `merlin cache pin PATH`. Collection respects active leases,
pins and configured simulator paths. Use [run archives](out-layout.md#archive-restore-and-gc)
for whole experiments.
