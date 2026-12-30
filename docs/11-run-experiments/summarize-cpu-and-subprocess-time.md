# Summarize CPU and subprocess time

A study with a **CPU budget** should use it. After this page you can sample the CPU use of a staged run, and split its subprocess time into compiling, linking, simulating and verifying.

## Turn sampling on

```yaml
cpu_budget: 15
sample_seconds: 5
```

`cpu_budget` in a study file is the size the [CPU pool](../12-output-directories-and-cache/cpu-slots-shared-between-runs.md) must have, and the number of CPUs the launching process must be bound to. A study refuses to start when either differs. `sample_seconds` is a key of the protocol. With it, the run appends one row to `utilization.jsonl` per interval. Sampling reads `/proc`, so it needs Linux.

## Print the summary

```sh
python -m merlin.agent.telemetry "$RUN_DIR"
```

The command works during a run and after it. It prints one JSON object:

| Field | Meaning |
|---|---|
| `cpu_fraction` | CPU seconds of the process tree, divided by elapsed seconds times the CPU allowance. Time spent waiting for the author is included in the elapsed time |
| `pool_samples` | Of all samples: how many found the pool `idle`, `saturated` (every slot held) or `queued` (a request waiting). A sample can be both saturated and queued |
| `subprocesses` | Count, CPU seconds, elapsed seconds and failures per phase |
| `attempts` | One entry per round of each author, with its tokens, its checks and its measure tiers |
| `promotions` | The accepted changes of the team stages, each with its own scores |

After a restart, `cpu_fraction` weights each process by its own allowance and duration. Slots held and requests queued are read at the moment of a sample, so short jobs can fall between two samples.

`attempts` lists every version an author graded for itself. `promotions` lists only what a [merge](merge-parallel-compiler-changes.md) accepted. Keep the two apart: a score that only the author measured is not a result.

## The four phases

| Phase | Counts |
|---|---|
| `compile` | Calls of the driver of the OOT compiler |
| `link` | Linking, with the compilation of native objects |
| `simulate` | Commands started by the common engine code |
| `verify` | Proof processes, including one that only validates an existing receipt |

The per-phase counters are collected on Linux with CPython. Elapsed seconds of parallel processes overlap, so their sum can exceed the wall-clock time. The sums cover instrumented subprocesses only and are not the utilization of the host.

Tiers that run side by side write their counters to `telemetry/gates/round-NNN/<tier>/phase-usage.jsonl` (or `measure/`) in the run directory, so the counters outlive the build directories. Tiers that run in sequence write `phase-usage.jsonl` at the top of the run directory.

`background_replays` counts individual development jobs at broker shutdown, including uncollected and cancelled work. Its elapsed seconds can overlap. A killed broker that cannot finish its log contributes no session.

Each measure tier of an attempt reports how many programs were timed and, under `executions` and `proofs`, how many results were [reused](reuse-simulations-within-a-run.md). Only a tier that passed reports a score.

`usage_source` of an attempt says where its token counts come from: `worker` is the author's own report, `session` the local counter of the agent runtime. Token counts and their recovery after an interruption are covered in [Read the records of a run](read-the-records-of-a-run.md#tokens).

Next: [Export the activity of a grade](export-the-activity-of-a-grade.md)
