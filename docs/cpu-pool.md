# CPU sharing

Compilers, graders and simulators share one pool per cache by default. Give
processes sharing a pool the same CPU allowance. Inspect it while a job runs.

```sh
merlin cache cpus
merlin cache cpus --json
```

```text
compile or link ──────────────────────┐
                                      ├─ reserve CPU slots ── run ── release
simulate ── wait for an engine permit ┘
```

Slots measure reservations. For actual CPU use, divide the change in process
CPU seconds by elapsed seconds and pool capacity over the same interval. A
15-CPU pool with 45 CPU seconds over 10 seconds averaged 30% utilization.
A remote author can take wall time without using local slots.

## What it counts

`--jobs` or `MERLIN_OOT_JOBS` caps programs in flight. Each compile and link
uses one slot. In a simulator's `run` declaration, `concurrency` limits
simultaneous launches and `cpus` reserves slots per launch. For example,
`{"concurrency": 8, "cpus": 2}` allows at most seven simultaneous simulations
in an otherwise idle 15-slot pool. Omit the cap to use the pool alone.
Both fields require positive integers. Run `merlin oot sims --check` to validate
the declarations.

| Priority, highest first | Typical request |
|---|---|
| `AGENT` | Interactive replay blocking an author |
| `GRADE` | Grade a submitted compiler |
| `PREPARE` | Prepare inputs |
| `CHECK` | Ordinary self-check or superseded background grade |

Within each priority the pool alternates among candidate compilers, then
among each candidate's grading processes. Without a candidate ID it uses
the process ID. A large request keeps its place while enough slots free up.
Grading can start expensive cases first and still return results in draw order.
A program's work time excludes the slot wait.

## Configuration

| Variable | Default or behavior |
|---|---|
| `MERLIN_CPUS` | CPU affinity of the current process |
| `MERLIN_CPU_POOL` | `<cache root>/cpu-pool`. Set `off` to disable waiting on slots and named limits. |
| `MERLIN_CPU_PRIORITY` | `GRADE`. Accepts a class name or number. Override one run with `merlin oot run --priority check`. |
| `MERLIN_CPU_PRIORITY_FILE` | May lower priority on the next request. Held and queued requests keep theirs. |
| `MERLIN_CPU_HELD` | Set by `child_env()` for children sharing a reservation. |

Use [cpu_pool.limit](../src/merlin/common/cpu_pool.py) before `slot()`.
Nested requests reuse held slots to avoid deadlock. Pass `child_env()` to child
processes and `carry()` to worker threads. The child environment defaults
OpenMP, MKL, OpenBLAS and NumExpr thread counts to the reservation size.
The kernel releases each slot's file lock when the last descriptor closes.

[Agent priorities](../src/merlin/agent/nodes/cpu.py) · [Cache location](cache.md)
