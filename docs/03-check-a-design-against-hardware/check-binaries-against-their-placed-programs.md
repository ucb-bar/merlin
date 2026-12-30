# Check binaries against their placed programs

Two archived Gemmini runs use the same ResNet-50 input, weights, quantized
interface and assignment of work. Both lowering summaries label every
**convolution** as scaled. Only one binary applies those scales.

## Replay the dispatch boundary

The [integration checks](../../tests/integration/oot/test_readout_replay.py)
require the retained experiment and integer capture. Run from the repository
root with the model frontend installed.

```sh
export MERLIN_TEST_READOUT=out/experiments/gemmini/compiler/review/parallel-el3/derived-workflow
export MERLIN_TEST_READOUT_BUNDLE=out/gemmini-experiment/integer-interlayer/qualification
ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  pytest -q tests/integration/oot/test_readout_replay.py
```

The test uses the retained compiler's plan and manifest for admission.
Allowing every currently recognized operation changes the partition.
The current final frontend check compares two conversions and the returned
tensor. Then `PlacedProgram.verify_contracts` checks every decoded dispatch
in order against the typed placement. The window check independently
reconstructs operands, bias, grouped scales and rectification from the body.
A JSON array can represent a tuple. An integer zero cannot represent a
Boolean flag.

All 54 corrected dispatches matched. The original lost the arithmetic on
all 53 windows. Dropping each scale or bias independently or toggling each
activation gave 159 rejections. The unmodified final classifier matched.
The [standalone unit test](../../tests/unit/oot/test_contract_replay.py)
covers malformed and type-confused projections without the archive.

## Replay a signed window

The second test reconstructs the entire first convolution from the pinned
capture. The top left corner uses 48 input elements and 99 padding zeros.
The first signed dot product is −3,405. Adding −39,298 and multiplying by
0.0027487038169056177 before rounding gives −117. Direct saturation gives
−128. The two predictions reproduce the respective Spike output digests
over 802,816 bytes and differ in 558,503 places. The test also checks the
spec's scalar exit on all 64 channels of the first 16 positions.

## Full-program observations

These are results of separate instrumented Spike runs on seed 20260831.
The tests above use the retained first-layer readback digests. They do
not rerun Spike or certify an arbitrary new binary.

| Observation | Original | Corrected |
|---|---:|---:|
| ELF SHA-256 prefix | e22c84e30d10 | 9c183c42a558 |
| Convolutions labeled scaled | 53 | 53 |
| Matching coefficient tables in the executable | 0 | 53 |
| Stores with wrong scale out of 44,599 | 44,536 | 0 |
| Stores missing a rectifier | 13,144 | 0 |
| Device values disagreeing on each call's own inputs | 7,877,669 | 0 |
| Logits differing from the quantized reference | 1,000 | 0 |
| Top class | 616 | 21 |

The corrected run used 1,660 grouped coefficients and 32 rectifiers.
Every store was decoded with its live configuration. The 53 convolutions
and one dense projection wrote 11,114,984 values, each covered once.
Following the 16 residual additions and other host operations as well
gives 10,853,636 differing device values *between* the runs. This includes
differences propagated from earlier layers.

In the independent source replay, omitting only the scales gave class
818, omitting only the rectifiers gave 685 and omitting both reproduced
all 1,000 original logits. The corrected output still differs from FP32
(relative L2 error 0.1323). This is one numerical counterexample. It
provides no accuracy distribution or timing comparison.

Next: [Check rounding when sums are split](check-rounding-when-sums-are-split.md)
