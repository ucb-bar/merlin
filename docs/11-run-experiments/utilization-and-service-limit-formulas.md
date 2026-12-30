# Utilization and service limit formulas

The [activity tables](export-the-activity-of-a-grade.md) report fractions and limits. After this page you can recompute each of them and say what it does and does not show.

Throughout, C is the number of **modeled cycles** of one program.

## Fractions of one unit

| Column | Formula |
|---|---|
| `active_fraction` | Cycles in which the unit was active, divided by C |
| `utilization` | Busy unit-cycles, divided by C times the capacity of the unit |
| `reservation_fraction` of a group | Busy unit-cycles of all its units, divided by C times their total capacity |

A unit with capacity 4 that is busy with 2 jobs for 50 of 100 cycles has an active fraction of 0.5 and a utilization of 100 / 400 = 0.25.

For host and device work that ran at the same time, the report gives bounds on the overlap from the active intervals it has. Adding the busy cycles of both would count the overlap twice.

## The roof

The roof asks how fast an ideal schedule could serve the work that was executed. With W the executed MACs, P the peak MACs per cycle of the model, B and D the **bytes read** from and written to DRAM, and R and S the DRAM service rates in bytes per cycle:

```text
L = max(W / P, B / R, D / S)      ideal service cycles
attainment = L / C
```

`limiting_service` names the largest term. `compute_utilization` is W / (P · C). The DRAM intensity is W / (B + D) MACs per byte, and every other boundary has an intensity from its own byte count. A program without MACs has no roof.

To compare schedules of the same source, hold `static_integer_macs` fixed: it counts the integer MACs of the source program, whatever the schedule does with them.

## The service limit

The service columns apply the same idea to every stream with a known rate: padded MACs over the compute rate, DMA bytes over the smaller of the port width and the inverse byte price, DRAM bytes over the port service.

| Column | Meaning |
|---|---|
| `service_limit` | The stream with the largest demand in cycles |
| `service_fraction` | That demand divided by C |
| `service_memory_to_compute` | Largest transfer demand divided by the compute demand. Above 1, transfers need more time than compute |
| `near_limits` | Every stream within 5% of the largest demand |
| `service_macs_per_cycle` | Useful MACs divided by the largest demand: the useful roof |

A low fraction does not mean that some resource was saturated. Look at command issue, queues and data dependencies first.

Next: [Calibrate service rates from measurements](calibrate-service-rates-from-measurements.md)
