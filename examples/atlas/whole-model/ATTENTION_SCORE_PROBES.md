# Gemma and π₀.₅ attention-score body probes

These measurements time only the source-derived Q·Kᵀ matrix contraction for
one head-shaped score body. They exclude query/key projections, RoPE, masks,
Gemma's soft-cap, softmax, the value product, output projection, host
dispatch, and model quantization error. They do **not** measure a complete
attention operator or layer.

Both programs were checked against exact scalar outputs and surrounding
memory using deterministic admitted E4M3 values with scale one on pinned
`npu_model` `47b8599`, `numerics="rtl"`, and the calibrated
`CurveMemoryBackend` curve SHA-256
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
The RTL fixtures have not been executed on RTL.

| Score body M,N,K | Scope | Checked launches | Model cycles | Actual DMA load + store | Verification |
| --- | --- | ---: | ---: | ---: | --- |
| [Gemma decode](evidence/gemma-decode-score-body-v1.json) `(1,160,256)` | Whole shape, one nonstreamed program | 1 | 78,035 / 78,035 | Unreported by body profiler | Two exact output and guard checks |
| [π₀.₅ expert](evidence/pi05-expert-score-complete-v2.json) `(50,1018,256)` | Whole shape, two streamed panels | 2 | 998,300 / 998,300 after one checked warmup | 1,048,576 + 131,072 bytes | Independent complete-receipt verifier passed |

The π₀.₅ score body's useful MXU0 peak fraction is 1.2747%, and its DRAM
resource-bound cycles are 79.9996% of measured model cycles. Those fractions
use the source body work as numerator. The Gemma profiler does not record
actual DMA bytes or resource charges, so the corresponding fields remain
unmeasured. Absolute cycles across these two shapes should not be interpreted
as a comparison at equal work.
The [verification summary](evidence/meeting-profile-verification-v1.json)
binds both reports to their compiled program hashes and distinguishes the
independent streamed-receipt check from the Gemma body profiler's own checks.
The [measured score-body sweep](MEASURED_ATTENTION_SCORE_SWEEP.md) adds 16
nearby shapes and records the M/N/K tile boundaries with the same scope.

## Reproduce

The compiled inputs are cases `case-000` and `case-008` from
[`ablate_attention_shapes.py`](ablate_attention_shapes.py). From the managed
task's `merlin/` worktree, use the pinned source tree and a fresh output path:

```sh
PYTHONPATH=src:../atlas-mlir:../atlas-mlir/python:../.tmp/npu_model_source \
  ../.tmp/npu-venv/bin/python ../atlas-mlir/tools/profile_looped_model.py \
  --compiled ../.tmp/attention-ablation-v1/cases/case-000 \
  --out ../.tmp/gemma-decode-score-body-v1.json --warmup 0 --repetitions 2 \
  --model-root ../.tmp/npu_model_source \
  --model-git-dir ../.tmp/npu-model-objects.git \
  --model-revision 47b8599d8ffbe5ddd96059ffe2b5be2427a410f5
../.tmp/npu-venv/bin/python \
  examples/atlas/whole-model/profile_complete_projection.py \
  --compiled ../.tmp/attention-ablation-v1/cases/case-008 \
  --out ../.tmp/pi05-expert-score-complete-v2.json \
  --fixture-name pi05_expert_score_v2 --warmup 1 --repetitions 2 \
  --atlas-mlir-root ../atlas-mlir --merlin-root . \
  --model-root ../.tmp/npu_model_source \
  --model-git-dir ../.tmp/npu-model-objects.git
../.tmp/venv/bin/python \
  examples/atlas/whole-model/verify_complete_projection_receipt.py \
  --receipt ../.tmp/pi05-expert-score-complete-v2.json \
  --compiled ../.tmp/attention-ablation-v1/cases/case-008 \
  --fixture ../.tmp/pi05-expert-score-complete-v2-rtl-fixture
```
