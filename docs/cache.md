# The shared store (`merlin cache`)

Experiments used to bring their own copies of what they needed, and the disk filled with
duplicates. On this machine in November 2026:

- **Model weights, once per stage and once per run.** The same 1.3 GB weights object appeared in
  six TinyLlama runs, and a 2.9 GB Gemma capture appeared in every smoke directory.
- **Virtual environments with their own torch.** uv's package cache was on `/` while the venvs
  were on `/work`. A hard link cannot cross filesystems, so every venv copied its wheels, at 5–8 GB
  each.
- **A chipyard per target.** Atlas's simulator build cloned bringup-chipyard: 16 GB.
- **A full workspace copy per graded round**, including any large inputs the workspace carried.

`merlin.common.cache` is the one place these files live, and `merlin cache` is how you look at it
and shrink it.

## Where it is

Set `MERLIN_CACHE` in the environment or in the repository's `.env`. The default is
`~/.cache/merlin`, but on this machine it should be a directory on `/work`.

The cache must be on the same filesystem as the runs (`MERLIN_OUT_ROOT`, `TMPDIR`): files reach a
run as hard links, which cost nothing, and a hard link cannot cross filesystems. Without that the
cache still works, but it copies instead of linking. `merlin cache where` warns when a run
directory is on another filesystem.

| Area | Holds | Managed by |
|---|---|---|
| `objects/` | content-addressed blobs (`objects/<aa>/<sha256>`, read-only); every large file anywhere in the store, and in every snapshot, is a hard link to one | Merlin |
| `weights/`, `bundles/`, `tests/`, `builds/`, `checkouts/` | *entries*: a directory named `<label>-<digest of its inputs>`, published atomically, read-only once published | Merlin (`publish`, `memo`, `merlin cache put`) |
| `models/` | `HF_HOME`, `TORCH_HOME` | the model hubs |
| `uv/`, `pip/` | `UV_CACHE_DIR` (with `UV_LINK_MODE=hardlink`), `PIP_CACHE_DIR` | uv, pip |
| `ccache/` | `CCACHE_DIR`, for Verilator's C++ | ccache |
| `sha256.json`, `pins.json`, `leases/` | the digest memo, what `gc` keeps, what running experiments hold | Merlin |

Every process Merlin starts gets those variables through `cache.env()`: grader tiers, the agent's
tool broker, and the tools it runs. A variable you already set wins. `merlin cache env` prints them
as shell exports for your own shell.

## What a run does with it

- **Round snapshots** (`merlin.agent.nodes.steps.snapshot`) copy the workspace with
  `cache.copy_tree`: each file of 1 MiB or more becomes a hard link to its object, and smaller
  files are copied, so they stay ordinary writable files. A round that leaves a large file
  unchanged adds nothing. The workspace template, version snapshots and final artifacts work the
  same way. Measured: three rounds of a workspace carrying a 95 MiB bundle took 287 MiB before and
  96 MiB after.
- **`merlin oot run`** deletes a passing program's ELF, objects and harness once it is checked; the
  verdict keeps the ELF's sha256, marked `"pruned": true`. A failing program keeps everything until
  the run directory passes `$MERLIN_OOT_RUN_CAP` (512 MiB by default). Final tiers
  (`MERLIN_FINAL=1`), `--keep` and `MERLIN_OOT_KEEP=1` keep everything.
- **Packages.** With `UV_CACHE_DIR` on the venvs' filesystem, a second venv with the same torch
  costs megabytes. Atlas's golden-generation venv went from 5.4 GB (CUDA torch, copied) to 1.1 GB
  (CPU torch, linked), and produces byte-identical goldens.
- **Bundles, weights and generated tests** go in with `merlin cache put <area> DIR` or
  `cache.memo(area, label, inputs, build)`: the first run builds and publishes, and later runs get
  the same entry (`cache.materialize` links it into a run directory).
- **Results already on disk** shrink with `merlin cache dedupe DIR`: identical large files become
  hard links to one object. The files become read-only. Use `--dry-run` first.

## Simulators and chipyard

Never clone chipyard per target or per experiment. A simulator builds out of tree against an
existing chipyard. The recipe is in [`examples/designs/mx_gemmini/sims/README.md`](../examples/designs/mx_gemmini/sims/README.md):
compile the generator against chipyard's `.classpath_cache/chipyard.jar`, then run chipyard's
`sims/verilator` make with `sim_dir` outside the tree. Put the result in `builds/<label>-<digest of
source commits and config>`, and point the design's `.env` at it. `cache.search_roots()`
(`checkouts/`, `builds/`) is where to look before cloning or building anything.

When a target needs a chipyard that differs from the shared one (Atlas needs `AtlasConfigs.scala`
and newer rocket-chip, shuttle and tacit submodules than `bringup-chipyard-426a862f`), that one
checkout goes in `checkouts/` once and is shared by every build and experiment.

## Shrinking it

```sh
merlin cache du                       # per area; a hard-linked file counts once
merlin cache gc --dry-run --max-size 300G
merlin cache gc --older-than 30       # entries unused for 30 days
merlin cache pin <path>               # keep it through gc
```

`gc` removes the least recently used entries until the limits hold, then every object nothing links
to. It never removes an entry that:
- is pinned
- contains or is a file a design's `sims/` declarations name on this host
- is held by a live lease (`cache.lease(paths, holder)` around an experiment)
