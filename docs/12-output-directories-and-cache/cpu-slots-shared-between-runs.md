# CPU slots shared between runs

Compilers, graders and simulators of all runs on a host share one pool of CPU slots, so that parallel studies do not oversubscribe the machine. After this page you can inspect the pool and say who gets a slot first.

## Inspect the pool

There is one pool per [cache](cache-shared-between-runs.md).

```console
$ merlin cache cpus
0/32 CPUs held, 0 waiting  (pool: out/cached/cpu-pool)
```

Slots measure reservations, not use: a process can hold a slot and sleep. For actual use, divide the CPU seconds your processes consumed in an interval by its length and by the size of the pool. With 15 CPUs, 45 CPU seconds in 10 seconds are 45 / (10 × 15) = 30%.

## What takes a slot

Each compile and each link takes one slot. A simulator declares its own needs in the `run` entry of its [engine declaration](../10-run-programs/README.md#engines-and-modeled-cycles):

```json
{"concurrency": 8, "cpus": 2}
```

`cpus` reserves two slots per launch and `concurrency` allows at most eight launches at once. In a pool of 15 slots that gives seven simultaneous simulations. `merlin oot sims` fails on a malformed declaration, and with **`--check`** it also exits with status 1 when an installed simulator differs from its pin.

A grading run works on several programs at once. `--jobs`, or `MERLIN_OOT_JOBS`, caps that number, and the pool remains the real limit.

## Who goes first

Requests are served by priority: `AGENT` (a replay that blocks an author), then `GRADE`, `PREPARE` and `CHECK`. Within a priority the pool alternates among the compilers being graded, so one study cannot starve another.

`MERLIN_CPUS` sets how many CPUs the pool has, `MERLIN_CPU_POOL=off` disables waiting, and `MERLIN_CPU_PRIORITY` sets the priority of a process. The docstring of [cpu_pool.py](../../src/merlin/common/cpu_pool.py) explains the mechanism and how to take slots from your own code.

Next: [Environment variables](../13-environment-variables/README.md)
