# Reuse simulations within a run

Authors of one run often build the same binary twice. After this page you can let a run reuse the simulation of an identical binary, and say what is never reused.

## The setting

```yaml
stages:
  performance:
    reuse_executions: true
```

With this key a stage stores a receipt for each development simulation under `execution-receipts/` in the run directory.

## What counts as the same

A receipt is reused when the executable, its inputs, the case, the measured scope, the settings of the engine, the timing model and the timeout are all equal. Reuse also needs an engine that:

- uses the `annotated-spike` driver (`spike-timing` for Gemmini),
- runs one job per launch, and
- was built from the commit its declaration pins.

## What still runs

| Step | Reused? |
|---|---|
| Compilation and admission of each candidate | Never |
| The checks after an execution | Never |
| A proof | Only for the same program, executable, linked data, design and checker |
| A final evaluation | Never. Identical binaries are executed again, each in its own lane |

A second request for a job that is already running waits for it without taking a CPU slot. A job that timed out is not started again for one hour and supplies no cycles. A changed binary runs at once.

A measurement asked for as fresh bypasses the receipts.

Next: [Check transfer sizes before scoring](check-transfer-sizes-before-scoring.md)
