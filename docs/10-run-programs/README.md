# Run programs

The runtime links compiled code and runs it on a simulator. After this page you can choose a simulator and say what its cycle counts mean.

## Engines and modeled cycles

An engine is one simulator build. A design declares its engines per fidelity in `sims/<fidelity>.json`, and the fidelity says what kind of evidence a run gives you.

| Fidelity | Evidence | Gemmini example |
|---|---|---|
| `functional` | Instruction semantics, no cycles | `spike` |
| `cycle-approx` | Modeled cycles: a timing model applied to the executed instructions | `spike-timing` |
| `cycle-accurate` | Cycles of the elaborated RTL | `gsim`, `verilator` |
| `fpga-sim` | Cycles on the declared FPGA platform | `firesim` |

Ask which engines you can use on your machine:

```console
$ merlin oot sims --target gemmini
design       fidelity        #  engine                 available  pin       chosen
gemmini      functional      0  spike                  no         absent
    spike: no spike: $MERLIN_EXT_CHIPYARD is not set (environment, gemmini/.env or root .env)
gemmini      cycle-approx    0  spike-timing           no         absent
```

Each row that says `no` is followed by the variable to set. Commands take `--fidelity LEVEL`, which picks the first usable engine of that level, or `--engine NAME`. **Modeled cycles** are cheap, so use them to rank candidates, and confirm a ranking that matters on a cycle-accurate engine.

## First and warm calls

The first call of a program pays for cold caches, so a timed measurement names the call it covers. `first` measures the first call and `warm` the second, after a reset of the output buffers.

```sh
for mode in first warm; do
  merlin oot qualify "$COMPILER" --blocks --bundle "$BUNDLE" --sites 1 --seed 7 \
    --fidelity cycle-approx --runtime-evidence --invocation "$mode" --out "$RUN/block-$mode"
done
```

Compare cycles only between measurements of the same mode. A **verdict** records it under `metrics.invocation_protocol`, and Merlin refuses a qualified baseline that was measured in the other mode.

## Beyond a plain run

Four pages cover what a platform port needs: [state between calls](carry-state-between-program-calls.md), the [host options](configure-the-host-code-build.md) of a compiler, [static drivers](generate-a-static-c-driver.md) and [asynchronous completion](complete-device-calls-asynchronously.md).

## Pages in reading order

1. [Run the phases of a bundle](run-the-phases-of-a-bundle.md)
2. [Carry state between program calls](carry-state-between-program-calls.md)
3. [Compile and link host code](compile-and-link-host-code.md)
4. [Configure the host code build](configure-the-host-code-build.md)
5. [Generate a static C driver](generate-a-static-c-driver.md)
6. [Complete device calls asynchronously](complete-device-calls-asynchronously.md)
7. [Run one binary on several simulators](run-one-binary-on-several-simulators.md)

Next: [Run the phases of a bundle](run-the-phases-of-a-bundle.md)
