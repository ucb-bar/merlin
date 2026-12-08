# The shared store (`merlin cache`)

The goal is to avoid both regenerating things and filling the disk with copies. Experiments used
to bring their own copies of what they needed, and to recompute them. On this machine in
November 2026:

- **Model weights, once per stage and once per run.** The same 1.3 GB weights object appeared in
  six TinyLlama runs, and a 2.9 GB Gemma capture appeared in every smoke directory.
- **Virtual environments with their own torch.** uv's package cache was on `/` while the venvs
  were on `/work`. A hard link cannot cross filesystems, so every venv copied its wheels, at 5–8 GB
  each.
- **A chipyard per target.** Atlas's simulator build cloned bringup-chipyard: 16 GB.
- **A full workspace copy per graded round**, including any large inputs the workspace carried.
- **The same work, done again every round.** A seeded run grades the unchanged seed version on the
  same hidden programs every round, and pays the full compile, link and simulation each time.

`merlin.common.cache` is the one place these results live. Each one is keyed by the inputs that
produce it, so a later run looks it up instead of regenerating it. `merlin cache` is how you look at
the store and shrink it. The rest of `out/` (models, tool outputs, experiments, archives) is described
in [out-layout.md](out-layout.md) and managed with `merlin out`.

## Where it is

The default is `<out root>/cached`, where the out root is `$MERLIN_OUT_ROOT`, else `out/`. On
this machine that is `/work/merlin/tasks/merlin-release-clean-20261105/merlin/out/cached`.
`MERLIN_CACHE`, set in the environment or in the repository's `.env`, overrides it. In a
worktree, `merlin setup` sets it to the main checkout's cache, so that worktree reuses the same
models, weights and builds instead of starting a cache of its own. `merlin setup --teardown` drops
the worktree's leases and pins before the worktree is removed.

The cache must be on the same filesystem as the runs (`MERLIN_OUT_ROOT`, `TMPDIR`): files reach a
run as hard links, which cost nothing, and a hard link cannot cross filesystems. Without that the
cache still works, but it copies instead of linking. `merlin cache where` warns when a run
directory is on another filesystem.

| Area | Holds | Managed by |
|---|---|---|
| `objects/` | content-addressed blobs (`objects/<aa>/<sha256>`, read-only); every large file anywhere in the store, and in every snapshot, is a hard link to one | Merlin |
| `weights/`, `bundles/`, `tests/`, `builds/`, `checkouts/` | *entries*: a directory named `<label>-<digest of its inputs>`, published atomically, read-only once published | Merlin (`publish`, `memo`, `merlin cache put`) |
| `runs/` | one program's outcome on one engine build for one compiler tree (`outcome.json`) | `merlin oot run` |
| `models/` | `HF_HOME`, `TORCH_HOME` | the model hubs |
| `uv/`, `pip/` | `UV_CACHE_DIR` (with `UV_LINK_MODE=hardlink`), `PIP_CACHE_DIR` | uv, pip |
| `ccache/` | `CCACHE_DIR`, for Verilator's C++ | ccache |
| `sha256.json`, `pins.json`, `leases/` | the digest memo, what `gc` keeps, what running experiments hold | Merlin |
| `cpu-pool/` | the host's shared CPU allowance: one flock'd slot file per CPU, queued requests, named limits ([cpu-pool.md](cpu-pool.md), `merlin cache cpus`) | `merlin.common.cpu_pool` |

Every process Merlin starts gets those variables through `cache.env()`: grader tiers, the agent's
tool broker, and the tools it runs. A variable you already set wins. `merlin cache env` prints them
as shell exports for your own shell.

## What a run does with it

- **Results are looked up before they are recomputed.** `merlin oot run` keys each program's outcome
  by everything that decides it:
  - the digest of the compiler repository's files
  - its compile and build commands
  - the program and its seeded inputs
  - the engine build's pinned digests and settings
  - the target, ISA, and declared provider link file digests
  - the code of Merlin's harness and reference

  Provider toolchains and verbatim provider link tokens bypass outcome reuse because
  the files they read can extend beyond the cache key.

  A key that is already known reuses the outcome; the check's detail says so, and how long it saved.
  When every program is known, even the repository's build step is skipped. Measured on the Gemmini
  fixture compiler with Verilator and 3 programs: 14.2 s the first time, 0.25 s the second, with the
  same cycles. Reuse needs a pinned engine build. It is off in final tiers (`MERLIN_FINAL=1`), with
  `--keep`, and with `MERLIN_OOT_FRESH=1`. Compile errors, link errors and timeouts are never stored:
  they are cheap to repeat, and may not repeat.
- **Captures** (`merlin design capture`, through `merlin.compiler.quantization.workload.capture_workload`) are keyed by
  - the workload
  - the recipe digest
  - the settings and their input files
  - model2MLIR's interpreter, commit and uncommitted changes

  The first study runs model2MLIR; every later one links the published bundle.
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
- **Whole-phase grading** (`merlin oot qualify --whole-phase`) stores each captured byte once.
  `capture.bin` holds the inputs and expected outputs, and the ELF reads them with `.incbin`. The
  outputs are zero-filled arrays that the harness sets to the complement of their expected bytes
  before the clock starts; the old harness stored that complement in both `capture.bin` and the ELF.
  Once a phase has run, `capture.bin` is deleted (the ELF holds the same bytes, and the bundle
  regenerates it). A passing phase then keeps only its records. A failing phase keeps its ELF,
  hard-linked into `objects/`, so identical ELFs from different experiments share their bytes.
  `--keep`, `MERLIN_OOT_KEEP=1` and final tiers keep everything. Measured with an 8 MiB input and a
  1 MiB output on Spike: 20.0 MiB before, 18.0 MiB while the phase runs, nothing after a pass, with
  the same cycles.
- **Transcripts and logs.** When an agent run stops, its `*.jsonl` and `*.log` files of 64 KiB or
  more are compressed (`merlin.common.disk.finish_run`): `.zst` when Python has zstd (3.14's
  `compression.zstd` or the `zstandard` package), else `.gz`. Nothing in Merlin reads them back after
  a run; `merlin.common.disk.open_text` reads any of the forms. A resumed run that writes the same
  log again appends a new frame, so nothing is lost. Measured on two real transcripts: 125.8 MiB to
  18.0 MiB (7.0x) in 2 s with gzip.
- **Packages.** With `UV_CACHE_DIR` on the venvs' filesystem, a second venv with the same torch
  costs megabytes. Atlas's golden-generation venv went from 5.4 GB (CUDA torch, copied) to 1.1 GB
  (CPU torch, linked), and produces byte-identical goldens.
- **Bundles, weights and generated tests** go in with `merlin cache put <area> DIR` or
  `cache.memo(area, label, inputs, build)`: the first run builds and publishes, and later runs get
  the same entry (`cache.materialize` links it into a run directory).
- **Results already on disk** shrink with `merlin cache dedupe DIR`: identical large files become
  hard links to one object. The files become read-only. Use `--dry-run` first.
- **Finalized generated payloads** can be written with `cache.write_artifact(path, data)` or
  copied with `cache.place(source, path)`. Large payloads share a read-only object on the same
  filesystem. Use these at publication boundaries. A new publication replaces its destination
  atomically, so a different path that refers to the previous object still sees the previous bytes.

## Simulators and chipyard

`merlin oot sims --setup` searches `$MERLIN_EXT_SEARCH` and then the cache's `checkouts/` and
`builds/`, so a build or checkout published there is found before anything is cloned or rebuilt.

When nothing local matches, `--clone DIR` makes a lean clone:
- `git clone --filter=blob:none --no-checkout`, a partial clone: file contents arrive only for the
  commit that is checked out, not for the whole history
- `git checkout <pinned commit>`
- `git submodule update --init --recursive --depth 1`, falling back to a full submodule fetch when
  the server will not serve a pinned submodule commit shallowly

The clone must end at the pinned commit, or setup fails. History needed later (`git log`, another
commit) is fetched on demand.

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

## Before an experiment starts

An agent run, a study and a workload capture first call `merlin.common.disk.guard`:
- When the cache holds more than `$MERLIN_CACHE_BUDGET` (default `500G`), it runs
  `merlin cache gc --max-size $MERLIN_CACHE_BUDGET`, with the same rules as above. `0` turns the
  budget off.
- When the filesystem that will hold the run's output has less than `$MERLIN_MIN_FREE` free (default
  `200G`), the run is refused before it writes anything, with a message saying how much is free.
  `0` turns the check off.
- When free space is below twice `$MERLIN_MIN_FREE`, it also logs the experiments unused for
  `$MERLIN_IDLE_DAYS` (default 30) days as archive candidates. It never archives them; see
  `merlin out archive` in [out-layout.md](out-layout.md).

`merlin oot run` and `merlin oot qualify --whole-phase --out DIR` check free space only, against
`$MERLIN_MIN_FREE` capped at 10G (one grading run writes kilobytes to megabytes, and its temporary
directory may sit on a small disk); a grading tier that hits it exits 2, a grader error, not a
failing compiler. Both variables are read from the
environment, then `.env`.
