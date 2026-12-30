# Reuse simulations within a run

A development run can share **verified work** across authors while each proposed compiler still runs on its inputs.

## The setting

```yaml
stages:
  performance:
    reuse_executions: true
```

With this key a stage stores a receipt for each development simulation under `execution-receipts/` in the **run directory**.

## What counts as the same

A receipt is reused when the executable, its inputs, the case, the measured scope, the settings of the engine, the **timing model** and the timeout are all equal. Reuse also needs an engine that:

- uses the `annotated-spike` driver (`spike-timing` for Gemmini),
- runs one job per launch, and
- was built from the commit its declaration pins.

## What still runs

| Step | Reused? |
|---|---|
| Shared lowering | Same prepared program, capture, numerical recipe, hardware rules, plan, compiler manifest and Merlin implementation |
| Candidate compiler and admission | Always run |
| Default LLVM object emission | Same LLVM input, flags and tool. The grader still checks the ABI and stack frames |
| Static harness link | Same object, startup, preprocessed harness, captured data, libraries, script and tools |
| The checks after an execution | Never |
| A proof | Only for the same program, executable, linked data, design and checker |
| A final evaluation | Never. Identical binaries are executed again, each in its own lane |

A second request for a job that is already running waits for it without taking a CPU slot. A job that timed out is not started again for one hour and supplies no cycles. A changed binary runs at once.

A fresh measurement bypasses receipts. Custom toolchains and link dependencies outside the built-in harness use the ordinary build path. The evaluator keeps build artifacts private and verifies their hashes on read.

In the telemetry summary, `subprocesses.reuse` counts hits and misses for lowering, object emission, linking and proof lookup. Inspect the execution record separately for simulator reuse.

Next: [Check transfer sizes before scoring](check-transfer-sizes-before-scoring.md)
