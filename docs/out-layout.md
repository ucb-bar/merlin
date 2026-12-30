# Run directories

Start with `merlin out ls` for run counts and status, `merlin out du` for disk
usage, or `merlin out index` to write `out/INDEX.md`. Set `MERLIN_OUT_ROOT` to
relocate the default output tree. Disk totals count hard links once, starting
with `cached/`.

```text
out/
├── experiments/<design>/<study>/
│   ├── experiment.json
│   └── runs/<UTC>-<study>-v<version>/
│       ├── run.json
│       └── <grant>/rep-<n>/
├── models/<workload>/<format>/{bundle,inspect,native}/
├── tools/{circt,cca}/<design>/
├── cached/
├── build/
├── artifacts/
├── runs/
├── archive/
└── scratch/
```

Use [path helpers](../src/merlin/common/paths.py) in code. Store reusable inputs
under `models/` or `tools/`, curated results in `artifacts/`, and disposable
output in `scratch/`. The top-level `runs/` holds suite runs.

## Start or resume a run

Choose a [study YAML](../examples/experiments/README.md). Its filename supplies
the study name. Preview the grant, checks and budget before preparing inputs. The plan
can also report missing prepared inputs.

```sh
study=examples/experiments/full/el3-optimizer.yaml
merlin agent describe "$study" --design gemmini
merlin agent study "$study" --design gemmini --plan
```

`output: {root: out/my-study, version: 3}` puts launches under
`out/my-study/runs/`. Relative roots start at the repository. Preparation
reserves a directory atomically and adds a numeric suffix on collisions.
`--out` selects a study directory explicitly. For a single agent run,
`merlin agent run CONFIG --resume` resumes the latest run for that config.
Use `--run-dir` to select one.

| Record | Look here for |
|---|---|
| `experiment.json` | Design, config, owner, session, source revision, input identities and latest run |
| `run.json` | Command, checkout state, host, process, times, resumes, status and final size |
| `<grant>/rep-<n>/` | One configuration and repeat. Inspect its stages, author snapshots and grades. |

[Run records](../src/merlin/common/experiment.py) include digests for files
and small input directories up to 256 MB. A resumed run retains its original
start time. Finished logs and JSONL files of at least 64 KiB may be compressed.
Use [disk.open_text](../src/merlin/common/disk.py) to read them.

## Archive, restore and gc

Start with a preview. Replace the experiment name with one from `merlin out ls`.

```sh
merlin out archive gemmini/el3-optimizer --dry-run
merlin out restore gemmini/el3-optimizer --keep --dry-run
merlin out gc --dry-run
```

- **Archive** an experiment by `<design>/<study>` or one launch by appending
  `/<run id>`. With `--older-than`, each eligible run gets its own archive.
  Merlin checks contents and SHA-256 hashes, records the archive in
  `archive/INDEX.tsv`, then replaces the original directory with
  `ARCHIVED.json`. Archives preserve hard links and do not follow symlinks.
- **Restore** the exact archived name or file. Merlin checks its digest and
  stages the data before replacing the stub. Use `--keep` to retain the archive.
- **Collect** scratch entries older than three days and empty directories.
  Idle experiments are reported for review. [Cache collection](cache.md) is separate.

Archive and collection protect active processes, immutable files, paths outside
the output tree and symlinked paths. `--force` waives only the two-hour
modification guard. [Implementation](../src/merlin/common/out.py)
