# Check a design with whole models

The [bank checks](check-the-timing-of-memory-loads.md) exercise each distinct image on a
controlled panel. The [application test](../../tests/integration/contracts/test_word_application.py)
uses the same pinned archive and interlocked executable with live operands.
It requires PyTorch, torchvision, safetensors and NumPy. Set
`MERLIN_TEST_WORD_ARCHIVE` and `MERLIN_IMAGE_RUNNER` as in the bank checks.

```sh
ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MERLIN_TEST_WORD_APPLICATION=1 pytest -qs tests/integration/contracts/test_word_application.py
```

## ResNet-50 v1.5

For the signed integer route, see [replaying projected readouts](check-binaries-against-their-placed-programs.md).

The test verifies the capture's files against the authenticated bundle and
runs the original FP32 model first. The CPU capability setting pins the
host **reduction order**. A different host path can change operand bytes even
when top-1 agrees.

```text
live FX value + weight → unfold if convolution → two signed E4M3 tensors
  → check scale exponents and operand digests → pad M, N, K to multiples of 32
  → run the archived program sequence for every output tile
  → verify BF16 digest → restore scale and bias → check FP32 layer digest
  → live normalization, activation, residuals or pooling → next contraction
```

[Image replay](../../tests/integration/contracts/word_contractions.py) passes
both BF16 column halves from one launch into the next, checks the untouched
input and guard bytes and requires a clean halt. A separate arithmetic
evaluator checks each intermediate of the first tile of each contraction.
The test writes a guarded memory digest per launch, the raw output per
layer and an `application.json` summary under pytest's temporary directory.

One captured input matched all 54 contraction sites (53 convolution and
one linear), 11,916 launches and 11,114,984 raw BF16 values. All 1,000
restored logits matched the archived quantized result, SHA-256
`d90c72575448c2ef86e32b46b5a3bb2ef7cec4e7f00602b5e8d2e0c6735ec6e7`.
Top-1 was 21. Logit RMSE against FP32 was 0.15700848.
The run checks archived image selection and live data dependencies.
The host still performs window gathering and non-contraction operations.
Whole-model RTL timing, accuracy on a dataset and generation of a fresh
compiler all require separate experiments.

## Rounding at the input to a contraction

[The scalar interpreter](../../src/merlin/contracts/numerics/arithmetic.py)
accepts broadcast integer arrays with the same port checks, i64 wrapping
and signed result narrowing as its single-word interface. This makes it
practical to compare every input code with an independent implementation.

```sh
pytest -q tests/unit/contracts/test_array_equations.py
MERLIN_TEST_ROW_RTL=/path/to/EE290SimConfig/gen-collateral \
  pytest -q tests/integration/contracts/test_native_packing.py
```

The 16-lane **RTL** takes two requests per output. The test alternates
consecutive requests with a one-cycle gap, checks response validity
and compares all 65,536 BF16 words at each exponent from −127 to +127.
The signed-exponent and encoded-byte equations and an independent
floating-point reference agree with all 16,711,680 RTL results. The
TorchAO test restricts inputs to its finite source domain and covers
16,646,400 word and scale pairs.

Rounding the significand before flushing matters at the first normal
FP8 value. At scale one, 31/2048 rounds up and 30/2048 flushes to
positive zero. Converting through a format with gradual underflow
before clearing its subnormals changes that boundary. The actual
calibrated TorchAO encoder already accounts for this distinction.

## Connecting stateful phases

A source product can span several physical calls. A physical call can
itself launch several images. [The interval checker](../../src/merlin/verification/phase_calls.py)
derives region inputs from first reads and outputs from downstream uses,
including values returned to the caller. It checks the **program order**,
device placement, result shapes, physical call ranges and launch counts.
The archive represents the right operand as rows of weights. For a
shared weight it flattens the leading input axes into rows. For batched
weights it checks equal batch axes and expects a call per batch element.
It refuses partial broadcasting.

Exchanging two equal-shaped calls preserves those shapes. Each interval
therefore also records a digest of the ordered operands, results, binaries
and ABI identities. Compare the digests against an authenticated run.
Shape checks alone cannot establish numerical agreement.

```sh
pytest -q tests/unit/verification/test_phase_intervals.py
# With the archive and runner from the bank checks
pytest -q tests/integration/contracts/test_phase_calls.py
MERLIN_TEST_ACTION_BOUNDARY=1 pytest -q tests/integration/contracts/test_action_boundary.py
```

The archive test writes an `intervals.json` per application in pytest's
work directory. The action test executes the first denoising projection
and a changed input. It reads the weight buffer directly from the pinned
PT2 archive and checks both outputs against an independent integer
equation. The extended tests require the local replay data described below.

### TinyLlama

The archive follows 198 device nodes in each phase. They expand to
1,562 physical calls and 17,952 image launches per phase. The prompt has
32 tokens. The stored decode consumes token 21363, even though the
highest prefill logit selects 29963. It verifies a fixed decode.

| Execution | Input | Top token | Comparison |
|---|---|---:|---|
| Prefill | 32 tokens | 29963 | Archived reference and scalar replay |
| Fixed decode | 21363 | 29970 | Archived reference and scalar replay |
| Greedy decode | 29963 | 29889 | Scalar replay |
| Greedy with one key cleared | 29963 | 29889 | Scalar replay with the same change |

All four native functional runs agreed with a separate CPU graph and
scalar dot evaluator on 32,000 BF16 logits and 720,896 cache words each.
Clearing the first 64-element key changed the fourth physical call's
operand. Re-encoding the key head from its cache and executing the same
query changed exactly one of its 64 scores. Across the decode, 1,511
calls had different operands and 1,510 had different results. The top
token stayed the same while 31,199 logits and 10,375 cache words changed.
The cache count includes the injected change.

The [cache test](../../tests/integration/contracts/test_cache_boundary.py)
uses the local native and scalar trajectories. It reissues both attention
scores and the full final greedy down projection on the interlocked image
runner. The latter uses 64 output tiles with three images each, covering
64, 63 and 49 ordered K32 panels. All 2,048 values matched. Separate
full-chip RTL probes covered the first output tile, using a frozen
predecessor result for each later launch. They checked 3,387 instruction
words and 731,328 guarded DRAM bytes. Strict issue still rejects the
schedule at instruction 10 as described in the bank checks.

### SmolVLA

The prefix produces 32 key and value arrays. Seven of 1,723 source
products lie beyond the prefix cache boundary. The comparison enumerates
their source regions. The 236 remaining prefix products expand to 920
physical calls. Each of ten velocity evaluations expands 148 products
to 596 calls. The final conversion runs entirely on the host.

The native functional run issued 383,410 launches. Reassembling all
351,082,561 BF16 words in batch order matched 1,716 logical product
digests from the retained independent integer reference. Starting from
the captured noise, each step recomputes the next FP32 state as
`x + (-0.1) * velocity`. All 1,600 final state values, 700 normalized
coordinates and 700 physical coordinates agree with the quantized
reference. The clean BF16 model differs in all 700 physical coordinates
(RMSE 0.017925, maximum absolute difference 0.075281).

| Single first-step change | First affected physical call | Changed next-state elements out of 1,600 |
|---|---:|---:|
| Flip the sign of the first noise value | 920, action projection | 1,483 |
| Clear the first key array | 926, attention scores | 1,523 |
| Clear the first value array | 941, weighted values | 1,505 |

The [action test](../../tests/integration/contracts/test_action_boundary.py)
also reissues all ten input projections when live readbacks are supplied.
The sign flip changes 717 of the first 720 output words and leaves the
other 49 rows unchanged. The three complete first-step controls above
are separate native runs.

### Local replay inputs

```sh
export MERLIN_TEST_CACHE_REPLAY=/path/to/paired-decode-replay
export MERLIN_TEST_ACTION_READBACKS=/path/to/isolated/calls
export MERLIN_TEST_ACTION_BOUNDARY=1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  pytest -q tests/integration/contracts/test_{phase_calls,action_boundary,cache_boundary}.py
```

The decode directory contains the pinned `cpu.json`, its two JSONL call
streams, scalar and native tensors and the captured query and projection
operands. The action directory holds one numbered JSON and NPY pair per
physical call, with `live.safetensors` and `actions.safetensors` in its
parent. These data sets are external test inputs. The tests validate
saved trajectories and execute selected images. They do not generate
new compilers, rerun the entire native trajectories, or establish
full-model RTL correctness, task success or speedup.

Next: [Check binaries against their placed programs](check-binaries-against-their-placed-programs.md)
