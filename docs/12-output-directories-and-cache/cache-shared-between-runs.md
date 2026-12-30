# Cache shared between runs

The cache stores what several runs can reuse: file contents, captured models, builds and the outcomes of compilations. After this page you know when a result is reused and how to keep the cache small.

## Where it lives

The default root is `cached/` in the [output tree](README.md). Set `MERLIN_CACHE` to share one cache across checkouts.

```console
$ merlin cache where
MERLIN_CACHE=out/cached
  objects    out/cached/objects
  weights    out/cached/weights
  ...
environment for the processes Merlin starts:
  HF_HOME=out/cached/models/huggingface
```

On one filesystem a run hard-links a cached file instead of copying it, so treat files that came from the cache as read-only.

## What runs again

A result is reused only when everything it depends on is unchanged. A capture depends on the workload, the recipe, the inputs and the frontend. A compiler outcome also depends on the compiler tree, the toolchain and the simulator.

A compiler that takes the placed program, a final grading tier and a run with `--keep` always run again. `MERLIN_OOT_FRESH=1` forces a fresh execution everywhere.

Two edits of a compiler can produce the same executable. With `MERLIN_EXECUTION_RECEIPTS` set to a directory, a development **grader** reuses the execution of an identical self-checking ELF. Compilation, admission and the checks after execution still run on every snapshot. A timeout is remembered as well: for an hour the same executable is not tried again, and it earns no score. A changed executable runs at once ([execution_receipts.py](../../src/merlin/oot/grading/execution_receipts.py)).

## Before an experiment starts

The [disk guard](../../src/merlin/common/disk.py) checks the filesystem that will hold the output. Set these values in the environment or in **`.env`**.

| Setting | Default | Effect |
|---|---:|---|
| `MERLIN_MIN_FREE` | `0` | No minimum by default. Set a reserve to refuse a study or a capture below it. Standalone grading caps a configured reserve at `10G`. |
| `MERLIN_CACHE_BUDGET` | `500G` | Above this size, the least recently used unprotected entries are collected. |
| `MERLIN_IDLE_DAYS` | 30 | Age at which the guard lists an experiment as a candidate for archiving. |

## Inspect and collect

```sh
merlin cache du
merlin cache gc --dry-run --max-size 300G
merlin cache dedupe "$RUN" --dry-run
```

`dedupe` replaces large files of a run with hard links to shared objects. To protect an entry from collection, pin it with `merlin cache pin PATH`.

Next: [CPU slots shared between runs](cpu-slots-shared-between-runs.md)
