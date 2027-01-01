# Vortex

One RV32 core of the Vortex GPU. It runs each instruction on a group of threads and splits the group at a branch.

| Fact | Value |
|---|---|
| Threads per group, groups, lanes | 4, 4 and 4 |
| Branch stack | One entry less than the threads of a group |
| Order at a split | The smaller nonempty part runs first. On a tie, the part that takes the branch |
| Predicate | Bit 0 of a register per thread, optionally inverted |
| Empty selection | `PRED` can fall back to a mask from a register |
| Arithmetic | 32-bit add, subtract and multiply, wrapping, on active threads only |
| Vote | Test bit 0 across active threads. A ballot places each result at its logical thread index |
| Shuffle | Read an active source within the selected range, otherwise keep the calling thread’s input |
| Barrier slots | 8 |
| `WSYNC` | Wait for earlier instructions in this warp to retire. No cache operation or inter-warp rendezvous |

A thread that is not active keeps the bits it had.

```sh
spec=examples/designs/vortex/spec
merlin design lint "$spec" --python --effects
merlin design system "$spec" --out "$OUT/vortex.json"
python -m pytest -q tests/unit/contracts/test_divergence.py
```

The [kernel manifests](kernels/) cover the design revision and a newer source inventory. Start with `sgemm2` for a tiled product or `dotproduct` for a reduction. [Profile the same image](../../../docs/10-run-programs/run-one-binary-on-several-simulators.md#profile-an-upstream-workload) on [SimX and RTLsim](sims/) to check where cycles go. Graphics, HIP and MPI examples can require separate toolchains.

`WSPAWN` starts fresh warps at the entry PC with only lane zero active. To work at full width, each warp enables its threads with `TMC`. Replay checks the active mask and the drain signals at each blocking `BAR`. It conservatively waits for a fence to retire before issuing another instruction from that warp.

Warp reuse, concurrent launches, nonblocking and global **synchronization**, IO, floating point and tensor instructions remain open. Register banking and cache capacities need evidence from a build.

| To check | Page |
|---|---|
| Split, join and predicate declarations | [Declare lane arithmetic and mask updates](../../../docs/01-describe-a-design/declare-lane-arithmetic-and-mask-updates.md) |
| Memory two groups share | [Check memory shared between hardware threads](../../../docs/03-check-a-design-against-hardware/check-memory-shared-between-hardware-threads.md) |
| The design against the Vortex RTL | [External references of the bundled designs](../../../docs/03-check-a-design-against-hardware/external-references-of-the-bundled-designs.md) |

The Vortex sources are pinned in [`provenance/sources.json`](provenance/sources.json).
