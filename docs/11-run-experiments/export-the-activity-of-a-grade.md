# Export the activity of a grade

A **verdict** with modeled cycles also holds what the host, the device and the memory ports did during each program. After this page you can export that as tables and know which table answers which question.

## Export

```sh
merlin agent activity "$VERDICT" --out out/scratch/activity
```

`$VERDICT` is the `verdict.json` of a grade. The command writes six CSV files and `summary.json`, which counts the rows and holds the digest of the verdict. `--plot` adds `activity.pdf` and `activity.png` and needs Matplotlib.

| File | One row per | Use it for |
|---|---|---|
| `programs.csv` | Tier and program | Cycles, speedup, placement, host instructions, bytes, MACs and the [service limit](utilization-and-service-limit-formulas.md) |
| `units.csv` | Unit of a program | Active cycles, reservations and utilization of each actor, resource and group |
| `streams.csv` | Boundary and direction | Amount moved, rate per cycle and MACs per byte |
| `overlaps.csv` | Pair of units | Cycles in which both were active |
| `counters.csv` | Counter | Instruction classes, device commands and wait cycles |
| `host_loops.csv` | Host loop | Loop bodies that stay on the host, found in the compiled program |

MAC stands for one multiply-accumulate.

## Read the tables with care

- A program whose timing is incomplete keeps its row, with empty cells. Never fill them in. The `missing` column says what is absent.
- Rows of different programs have different windows. Do not add cycles or bytes across them.
- The streams of one program can carry the same data: bytes that leave DRAM also pass the DMA port and local memory. Keep their rates apart.
- `sites`, `host_sites`, `dispatches` and the `static_integer_*` columns count each recognized placement once. They say nothing about how often a site runs, or about scalar work on the host.
- Host activity has its own columns. `host_exceeds_service` marks a program whose busiest CPU resource was reserved for longer than the largest device or memory demand would take. That is a hint to look at host work. The reservation can overlap device work, so it is not the time the host alone cost.

The rates behind the roof columns belong to the **timing model** the engine was built with. Bandwidth of real silicon, and how many compute lanes were busy, need a [hardware counter trace](add-a-hardware-counter-trace.md).

Next: [Utilization and service limit formulas](utilization-and-service-limit-formulas.md)
