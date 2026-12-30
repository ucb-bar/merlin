# Output directories and cache

Everything Merlin writes goes under one **output tree**, `out/` in the repository by default. After this page you can find any output and archive what you are done with.

## The output tree

```text
out/
├── experiments/<design>/<study>/
│   ├── experiment.json
│   └── runs/<run id>/
│       ├── run.json
│       └── <grant>/rep-<n>/
├── models/<workload>/<format>/{bundle,inspect,native}/
├── tools/circt/<design>/
├── cached/
├── artifacts/
├── archive/
└── scratch/
```

Studies and their runs go to `experiments/`, inputs you reuse to `models/` and `tools/`, and anything disposable to `scratch/`. `cached/` is the [shared cache](cache-shared-between-runs.md). Set `MERLIN_OUT_ROOT` to move the whole tree.

```console
$ merlin out ls
no experiments in out/experiments
$ merlin out du
cached/           16.0K          0 files
total             16.0K  (a hard-linked file counts once)
```

## How a run is named

A run directory is named `<UTC time>-<config stem>`. A study that sets `output:` chooses its own root and gets a version in the name:

```yaml
output: {root: out/my-study, version: 3}
```

This study puts its launches under `out/my-study/runs/<UTC time>-<study>-v3`.

Inside a run, `<grant>/rep-<n>/` is one configuration and repeat, with the snapshots of the author and the grades ([records of a run](../11-run-experiments/read-the-results-of-a-study.md#records-of-a-run)). `experiment.json` and `run.json` record the design, the command, the source revision and digests of the inputs. A digest is computed only where it is cheap: for a file of up to 256 MiB, and for a directory of up to that size with at most 200 files. A larger input is recorded with its path and size only.

A finished run may compress its `.log` and `.jsonl` files of 64 KiB or more. Read them with `open_text` from [disk.py](../../src/merlin/common/disk.py), which opens a file whether it was compressed or not.

## Archive, restore and gc

All three commands take **`--dry-run`**. Start with it:

```sh
merlin out archive gemmini/el3-optimizer --dry-run
merlin out restore gemmini/el3-optimizer --keep --dry-run
merlin out gc --dry-run
```

`archive` packs an experiment, named `<design>/<study>`, checks the archive against the original and replaces the directory with a stub. `restore` verifies the digest and puts the data back. `gc` removes old scratch entries and lists idle experiments as candidates for archiving. It never touches the cache, which has [its own collection](cache-shared-between-runs.md#inspect-and-collect).

## Pages in reading order

1. [Cache shared between runs](cache-shared-between-runs.md)
2. [CPU slots shared between runs](cpu-slots-shared-between-runs.md)

Next: [Cache shared between runs](cache-shared-between-runs.md)
