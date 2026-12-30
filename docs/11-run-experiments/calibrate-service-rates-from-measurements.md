# Calibrate service rates from measurements

The [service limit](utilization-and-service-limit-formulas.md#the-service-limit) uses the rates the **timing model** declares. After this page you can replace them with rates that a set of development programs reached, and read the second set of columns this adds.

## Add a calibration grade

```sh
python -m merlin.agent activity evaluation/verdict.json --out analysis \
  --calibrate-from development/verdict.json --plot
```

The second **verdict** comes from a development grade with the same timing model. For each stream, Merlin takes the rate per cycle that every program of that grade reached over its whole window and keeps the 95th percentile (nearest rank). A stream needs positive rates from at least five different executables, and the compute stream must be among them.

## What is refused

| Condition | Reason |
|---|---|
| A program name or an executable occurs in both grades | The limit would be fitted on the programs it judges |
| The two grades name different timing models | Rates of different models do not compare |
| The grades measured different calls (`first` or `warm`) | Same reason |
| The calibration grade failed | Its rates are not trusted |

## The added columns

`programs.csv` gets a `p95_` column beside each `service_` column, and `streams.csv` gets `p95_per_cycle` and `p95_cycles`.

| Column | Meaning |
|---|---|
| `p95_fraction` | Largest demand at the calibrated rates, divided by the cycles of the program |
| `p95_outside_envelope` | True when that demand exceeds the cycles: the program was faster than the calibration set suggests is possible |
| `p95_unrated` | Streams that moved data but have no calibrated rate |
| `host_exceeds_p95` | As `host_exceeds_service`, against the calibrated demand |

## How far to trust it

A calibrated rate depends on which programs were in the development grade, and it includes their stalls. Use shapes that differ from the evaluated ones and the same call mode. Before you treat a ranking as stable, compare several independent calibration grades.

Next: [Add a hardware counter trace](add-a-hardware-counter-trace.md)
