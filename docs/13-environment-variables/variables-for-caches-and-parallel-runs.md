# Variables for caches and parallel runs

These variables bound the disk space and the processors Merlin uses, and control what a grading run keeps. After this page you can fit Merlin to a small disk or a shared host.

## Disk space

[Cache shared between runs](../12-output-directories-and-cache/cache-shared-between-runs.md) explains the cache; these are its settings.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MERLIN_CACHE` | `cached/` in the output tree | The cache directory. |
| `MERLIN_MIN_FREE` | `200G` | Minimum free disk space. A study or a capture that starts below it is refused. |
| `MERLIN_CACHE_BUDGET` | `500G` | Size of the cache above which the least recently used entries are collected. |
| `MERLIN_IDLE_DAYS` | `30` | An experiment unused for this long is reported as a candidate for `merlin out archive` when space is low. |
| `MERLIN_SHA256_CACHE` | `sha256.json` in the cache | The file that remembers digests of large files. |
| `MERLIN_STAT_MEMO` | `1` | `0` recomputes every digest and ignores the remembered ones. |

```sh
# .env on a laptop
MERLIN_MIN_FREE=20G
MERLIN_CACHE_BUDGET=50G
```

## Processors

[CPU slots shared between runs](../12-output-directories-and-cache/cpu-slots-shared-between-runs.md) explains the pool. Export these variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MERLIN_CPUS` | the processors this process may use | Size of the pool. |
| `MERLIN_CPU_POOL` | `cpu-pool/` in the cache | The pool directory. `off` turns the pool off. |
| `MERLIN_CPU_PRIORITY` | set by the caller | The class a process queues in, as a name or a number. |
| `MERLIN_CPU_PRIORITY_FILE` | unset | A file holding a class. It can lower the priority of a running process, never raise it. |
| `MERLIN_CPU_BACKGROUND_RESERVE` | `0` | Slots that background grades leave free for interactive checks. |
| `MERLIN_OOT_JOBS` | the pool size | Programs that one `merlin oot` grading run works on at once. Same as `--jobs`. |

```sh
MERLIN_CPUS=8 MERLIN_OOT_JOBS=4 merlin oot qualify ...
```

Every Merlin process on the host shares eight slots, and this run compiles four programs at a time.

## What a grading run keeps and reuses

| Variable | Default | Meaning |
| --- | --- | --- |
| `MERLIN_OOT_KEEP` | off | `1` keeps every file of every program. Otherwise a passing program keeps its records and loses its binary and objects. |
| `MERLIN_OOT_RUN_CAP` | 512 MiB, given in bytes | Size of a run directory above which failing programs after the first two are thinned too. |
| `MERLIN_OOT_FRESH` | off | `1` measures every program again and ignores earlier outcomes in the cache. |
| `MERLIN_EXECUTION_RECEIPTS` | unset | A directory of receipts. A development grade reuses the execution of an identical self-checking binary recorded there. |
| `MERLIN_PHASE_LOG` | unset | A file that receives one JSON line per child process and per CPU slot: the phase, the waiting time, the elapsed and the processor time. |
| `MERLIN_SCHEDULING_ADMISSION_REPORT` | `1` | `0` silences the line the transformation library prints for each decision to accept or refuse a schedule. |

## Hide files from a compiler author

`MERLIN_AGENT_DENY` lists paths, separated by colons, that an agent writing a compiler must not read: for example a finished compiler for the same design. The lists in the environment and in the root `.env` both apply.

`MERLIN_AGENT_ALLOW` lists the only folders outside the system folders that a Claude Code author may read, separated by colons. Without it, such an author reads everything that is not denied.

Next: [Variables for study inputs](variables-for-study-inputs.md)
