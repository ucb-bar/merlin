# The output folder (`out/`)

Everything Merlin generates goes under one folder, `out/` at the top of the checkout. Set
`MERLIN_OUT_ROOT` to put it somewhere else. Each kind of output has one fixed place, so a later
experiment can find and reuse what an earlier one made, and so old results can be packed away
without guessing what they are. `merlin out` shows what is there and keeps it small.

## The tree

```
out/
  cached/                         the shared store: weights, bundles, builds, checkouts (merlin cache)
  models/<workload>/<format>/     captured models, reused as experiment inputs
      bundle/                     the m2m bundle (bundle.json and its files)
      inspect/                    what `merlin frontend inspect` wrote (REPORT.md, programs/...)
      native/                     host-CPU builds from `merlin verify --native`
  models/INDEX.md                 every inspected bundle (written by `merlin frontend inspect`)
  tools/<tool>/<design>/          tool outputs reused across experiments
                                  (circt facts: tools/circt/<design>/facts.json; cca lifts: tools/cca/<design>/<program>/)
  experiments/<design>/<name>/    one folder per experiment, named like
                                  examples/designs/<design>/experiments/<name>/
      experiment.json             what the experiment is (see below)
      runs/<run id>/              one folder per launch; the run id is the UTC start time plus a label,
          run.json                e.g. 20261130T142233Z-run or 20261130T150102Z-study
      README.md, notes, packs     anything people add by hand goes at the top level
  build/                          build outputs
  artifacts/                      curated products for papers and releases
  runs/                           legacy: suite runs from the aet tooling (still read and written)
  archive/                        packed cold experiments and runs, and archive/INDEX.tsv
  scratch/                        throwaway output; `merlin out gc` removes entries older than 3 days
  INDEX.md                        written by `merlin out index`: what is here, sizes, last use
```

In code, the places come from `merlin.common.paths`: `models_dir()`, `model_dir(workload, format)`,
`tools_dir()`, `experiments_dir()`, `experiment_dir(design, name)`, `run_dir(design, name, label)`
(which creates a new, unique run folder), `archive_dir()`, `scratch_dir()`, plus the older
`build_dir()`, `artifacts_dir()` and `runs_dir()`. Code never spells `out/...` itself.

## What goes where

| You are making | It goes to | Default of |
|---|---|---|
| a run of an agent config | `experiments/<design>/<name>/runs/<time>-<config stem>/` | `merlin agent run` |
| a study (many runs of one config) | `experiments/<design>/<name>/runs/<time>-<study stem>/<grant>/rep-<k>/` | `merlin agent study` |
| a model capture | `models/<workload>/<format>/bundle/` | (pass it as `--out` to model2MLIR) |
| a frontend inspection | `models/<workload>/<format>/inspect/` | `merlin frontend inspect` |
| a host-native build of a bundle | `models/<workload>/<format>/native/` | `merlin verify --native`, `merlin.api.verify(native=True)` |
| RTL facts | `tools/circt/<design>/` | (pass it as `--out` to `merlin circt extract`) |
| a CCA lift or comparison | `tools/cca/<design>/<program>/` | (pass it as `--out` to `merlin cca lift`) |
| a one-off demo, a quick look | `scratch/<anything>/` | |

`<design>` and `<name>` come from where the config file sits:
`examples/designs/gemmini/experiments/compiler/run.json` runs in
`out/experiments/gemmini/compiler/`. A config anywhere else (for example `examples/agent/requantize/run.json`)
goes to `out/experiments/misc/<config name>/`, unless the config says `"design": "<design>"`.
A `run_dir` in the config, `--run-dir` on the command line, or a study's `"out"` / `--out` still wins.

## Starting an experiment so it lands in the right place

Put the config in `examples/designs/<design>/experiments/<name>/` and run it without a run directory:

```sh
merlin agent run examples/designs/gemmini/experiments/compiler/run.json --level 3
#   -> out/experiments/gemmini/compiler/runs/20261130T142233Z-run/
merlin agent run examples/designs/gemmini/experiments/compiler/run.json --resume
#   -> the newest run of that config, continued
merlin agent study examples/designs/gemmini/experiments/compiler/study.json
#   -> out/experiments/gemmini/compiler/runs/20261130T150102Z-study/EL1/rep-0/ ...
```

Each launch is a new run. `merlin agent run --resume` and `merlin agent final` without `--run-dir`
use the newest run of the config. Starting a study again continues its newest run until that run is
`done` (every arm finished); after that, starting it again begins a new run. `--plan` and
`--report` look at the newest run, whatever its status. Runs and studies started before this
layout, under `out/agent/<name>` and `out/agent/studies/<name>`, are still found when the new place
holds none.

Python code that starts its own experiments uses `merlin.common.experiment`:

```python
from merlin.common import experiment

run = experiment.start("gemmini", "compiler", config_path, {"weights": weights_path}, label="sweep")
...                                   # write into run
experiment.finish(run, "done")        # end time, status, size; compresses large logs
```

or `with experiment.recording(run_dir, config_path, inputs) as outcome: ...`, which records
`failed` when the block raises.

### experiment.json and run.json

`experiment.json` says what the experiment is: design, name, the source config (repository-relative),
the git commit when it was created, its inputs (path, size, and a sha256 for files and small
directories up to 256 MB, using the cache's digest memo), the owner and session (`$MERLIN_SESSION`,
else the task folder's name), and the last run.

`run.json` says what one launch did: git commit and whether the checkout had uncommitted changes,
the command line, working directory, host and pid, inputs with digests, start and end time, status
(`running`, `done`, `interrupted`, `failed`, or `partial` for a study with unfinished arms), a
`detail` such as the agent's stop reason, and the run's size once it ended. A resumed run keeps its
start time and gains a `resumed` list.

## Looking at it

```sh
merlin out ls            # experiments: runs, size, last used, status
merlin out du            # size of each top-level folder
merlin out index         # write out/INDEX.md
```

Sample output:

```
$ merlin out ls
experiment          runs      size  last used          age  status
gemmini/compiler       1     28.0K  2026-11-30 08:28    0m  done
gemmini/raw-matmul     1    208.0K  2026-10-21 08:28   40d  unrecorded

$ merlin out du
cached/            8.0K          1 files  2026-11-30 08:28
models/           16.0K          0 files  2026-11-30 08:28
experiments/     256.0K          4 files  2026-11-30 08:28
scratch/          12.0K          1 files  2026-11-30 08:28
agent/             8.0K          0 files  2026-11-30 08:28  (not in the layout)
total            316.0K  (a hard-linked file counts once)
```

A file hard-linked from several places (cache objects are) is counted once, in the first folder
listed, `cached/` first. Folders that are not part of the layout are marked; they are older output
still to be moved into place.

## Archive, restore and gc

```sh
merlin out archive gemmini/raw-matmul --dry-run        # what would be packed
merlin out archive gemmini/raw-matmul                  # the whole experiment
merlin out archive gemmini/raw-matmul/20261021T082850Z-study   # one run
merlin out archive gemmini/raw-matmul --older-than 14  # each run unused for 14 days, one archive each
merlin out restore gemmini__raw-matmul                 # or gemmini/raw-matmul, or the file name
merlin out gc --dry-run                                # scratch older than 3 days, empty folders
```

**archive** packs the folder into `archive/<design>__<name>[__<run id>].tar.zst`, or `.tar.gz` when
this Python has no zstd. Symlinks are packed as links, never followed, and files hard-linked to each
other stay linked. Before it deletes anything it reads the archive back, checks that every file and
folder is listed and that every file's sha256 matches what was packed, and records the archive's
sha256. It then appends a row to `archive/INDEX.tsv` (time, event, archive, source, files, bytes,
packed bytes, sha256), removes the folder, and leaves an `ARCHIVED.json` in its place saying where
the data went and how to restore it. `merlin out ls` shows such an experiment as `archived`.

**restore** finds the archive by file name, by `<design>__<name>[__<run>]`, or by
`<design>/<name>[/<run>]`. It checks the archive's sha256 against `INDEX.tsv`, unpacks it into a
staging folder, and moves it to where it came from, which must hold nothing but the
`ARCHIVED.json` stub. The archive file is removed afterwards unless you pass `--keep`, and
`INDEX.tsv` gets a `restored` row.

**gc** removes entries of `scratch/` unmodified for `--days` (default 3) and empty folders anywhere
except `cached/`. It reports experiments unused for `--idle-days` (default 30) as archive
candidates, with the command to archive each, but never archives or deletes one. It never touches
`cached/`; that is `merlin cache gc` ([cache.md](cache.md)).

### What they refuse

`archive` and `gc` refuse a target, and change nothing, when:

- a live process holds a file or its working directory under it (from `/proc/*/fd` and `/proc/*/cwd`),
  or its `run.json` says `running` with a live pid on this host;
- it contains an immutable file (`lsattr` shows `i`);
- anything under it was modified in the last two hours. `--force` waives this rule only;
- it is, or is reached through, a symlink, or lies outside `out/`.

## Low disk space

`merlin.common.disk.guard` runs before every agent run, study and workload capture. Besides keeping
the cache within its budget and refusing a full disk ([cache.md](cache.md#before-an-experiment-starts)),
it logs the experiments unused for `$MERLIN_IDLE_DAYS` (default 30) days, largest first, when free
space is below twice `$MERLIN_MIN_FREE`. It only reports them; run `merlin out archive` yourself.
