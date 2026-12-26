# The host's CPU pool (`merlin cache cpus`)

Several Merlin processes often run on one machine at once: the arms of a study, a background
`oot_run` job, a grader tier, a `merlin oot run` an agent started. Each used to size its own
parallelism from the CPU count, so together they asked for several times the machine. The CPU pool
(`merlin.common.cpu_pool`) is one allowance per host that all of them share. Before CPU-bound work
(a compile, a link, a simulator run), a process takes a *slot* and waits if none is free.

## What it counts

- **Capacity.** `MERLIN_CPUS`, else the CPUs the process may run on (its affinity). Every process on the host should see the same value.
- **Slots.** One file per CPU in `<pool>/cpus/slot-<n>`. Holding a slot means holding an exclusive
  `flock` on its file. A process that dies, even by `kill -9`, releases its slots, because the
  kernel drops the lock with its last file descriptor. Nothing has to clean up.
- **Priority.** A request that has to wait queues as a file in `<pool>/cpus/waiters/`, named by its
  priority and arrival time. A waiter takes free slots only when enough are free for every live
  waiter ahead of it too. Work is served in this order across all processes: `AGENT` (work an
  agent is waiting on), then `GRADE`, then `PREPARE`, then `CHECK` (an author's self-checks).
  Within a class, Merlin considers each waiting process's oldest request before
  its second, breaking ties by arrival time. This lets a short check join a busy queue
  without waiting for every case in another process's batch. A request that names no class gets
  `MERLIN_CPU_PRIORITY`: a class name in any case, or its number. When that is unset, it gets
  `GRADE`. The agent sets the variable for what it starts (`merlin.agent.nodes.cpu`): `GRADE` for
  grader tiers, `CHECK` for ordinary self-checks and `AGENT` for interactive replays
  in early tuning and team stages. `merlin oot run --priority check` sets it
  for one run.
- **Lowering a running process.** `MERLIN_CPU_PRIORITY_FILE` names a file holding a class. It is
  read at every request, and when it names a lower class than the request would get, the request
  takes that lower class. It never raises a class. Slots already held, and requests already
  waiting, keep theirs. An agent run that grades in the background gives each grade such a file:
  when a newer snapshot arrives, it writes `CHECK` into the older grades' files, so their next
  compiles and simulations wait behind the newest snapshot's (see
  [the agent README](../src/merlin/agent/README.md#background-grading)).
- **Nested requests reuse the slot already held.** A thread that holds a slot and asks for another
  runs inside the one it has. Waiting there could deadlock, with every slot held by someone
  waiting for a second one. A child process started with `cpu_pool.child_env()` while a slot is
  held inherits it (`MERLIN_CPU_HELD`), and so do worker threads started through
  `cpu_pool.carry()`. A grading run started inside a slot therefore works within that slot's CPUs.
- **Thread counts.** `child_env()` also sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to the slot's size, unless they are already set.
  Without that, a numeric library inside a one-CPU slot would start a thread for every CPU.
- **Named limits.** `cpu_pool.limit(name, n)` allows at most `n` holders of `name` on the host at
  once (`<pool>/limits/<name>/`). A simulator's declaration uses one to cap how many of its runs
  execute at once (below). Take a limit before a CPU slot, so no CPU sits held while its holder
  waits for the limit.

## Where it is and how to turn it off

The pool lives in `<cache root>/cpu-pool` (see [cache.md](cache.md)). Every process that
shares a cache therefore shares a pool. `MERLIN_CPU_POOL=<dir>` moves it.
`MERLIN_CPU_POOL=off` turns it off: slots and limits then never wait.

| Variable | Meaning |
|---|---|
| `MERLIN_CPUS` | the allowance, in CPUs (default: this process's affinity) |
| `MERLIN_CPU_POOL` | the pool directory, or `off` |
| `MERLIN_CPU_PRIORITY` | the default class: `agent`, `grade`, `prepare`, `check` (any case), or a number |
| `MERLIN_CPU_PRIORITY_FILE` | a file naming a class; read at every request, it can lower the default class, never raise it |
| `MERLIN_CPU_HELD` | set by `child_env()` inside a slot; the child runs inside its parent's slot |
| `MERLIN_OOT_JOBS` | the most programs one `merlin oot run` works on at once (default: the allowance) |

## Seeing it

```bash
merlin cache cpus            # held/capacity, each holder (CPUs, class, pid, label), queued requests, limits
merlin cache cpus --json
python -m merlin.common.cpu_pool
```

## What uses it

`merlin oot run`, `qualify` and whole-phase qualification hold one slot to compile and link each
program. To simulate it, they take a place under the engine's declared cap, then `run.cpus` slots.
`--jobs` (or `MERLIN_OOT_JOBS`) is now only an upper bound on how many programs are in flight, and
it defaults to the whole allowance. Within a run, the most expensive programs start first so the
run does not end on one long straggler. The cost is the seconds each program's last recorded
outcome took, when every program has one, and otherwise its size (the product of its shape).
A panel with a qualified baseline starts the cases with the largest baseline cycle counts first.
Results keep the drawn order. An outcome's `seconds` counts the work only, not time spent waiting
for a slot.

A simulator declares its host limits in its option's `run` in `examples/designs/<target>/sims/*.json`:

```json
"run": {"concurrency": 8, "cpus": 1, "args": ["..."]}
```

`concurrency` is the most runs of that engine at once across every Merlin process on the host
(absent: no cap beyond the pool). `cpus` is how many slots each run holds (default 1; more for a
multi-threaded Verilator build). `merlin oot sims` prints both. A value that is not a positive
integer makes the declaration invalid. Use `merlin oot sims --check` to validate the declaration.
