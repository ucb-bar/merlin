# Shared cache

Merlin stores reusable captures, weights, tests, and builds in `<out root>/cached` by default. Set `MERLIN_CACHE` to share the cache across checkouts. Large artifacts are content-addressed and materialized as hard links when the cache and run directories share a filesystem. Cache entries are read-only. `merlin cache where` reports the effective directory.

| Area | Contents |
| --- | --- |
| `objects/` | Content-addressed file payloads |
| `weights/`, `bundles/`, `tests/`, `builds/`, `checkouts/` | Reusable entries keyed by their inputs |
| `runs/` | Eligible compiler outcomes on pinned engines |
| `models/`, `uv/`, `pip/`, `ccache/` | Model, package and compiler caches |
| `leases/`, `pins.json` | Entries protected by active consumers or explicit pins |

Model capture reuse includes the workload, recipe, inputs and frontend identity. Compiler outcome reuse includes the compiler tree, test input, toolchain and pinned simulator. Interface-input grading, final tiers, `--keep`, and `MERLIN_OOT_FRESH=1` bypass outcome reuse. Saved receipts identify the engine and artifact used.

```sh
merlin cache where
merlin cache du
merlin cache gc --dry-run --max-size 300G
merlin cache pin PATH
```

Cache collection respects live leases, explicit pins and configured simulator paths. A run can deduplicate an existing output directory with `merlin cache dedupe DIR --dry-run` to preview the changes. See [output layout](out-layout.md) for archiving entire runs.

## Before an experiment starts

Agent runs, studies and workload captures check the filesystem where they will write. `MERLIN_CACHE_BUDGET` defaults to `500G` and may trigger cache collection. `MERLIN_MIN_FREE` defaults to `200G` and controls the minimum free space for a full run. The standalone OOT grading commands cap their minimum free space check at `10G`. These settings can be configured in the environment or `.env`.
