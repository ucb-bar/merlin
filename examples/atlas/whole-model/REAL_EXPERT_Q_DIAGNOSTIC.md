# π₀.₅ expert Q projection: checkpoint operands on Atlas's device model

This receipt covers **one complete Q projection** of expert decoder layer 0,
`M=50, N=2048, K=1024`. It uses the public `pi05_base` checkpoint weight and
the activation produced by the pinned PyTorch source layer from seeded hidden
state and condition. It is one projection within one layer, not a complete
attention, layer, denoising step, or model run. The source activation is not a
representative calibration set.

## Exact measurement

The [operand manifest](evidence/pi05-expert-q-real-operands-v1.json) pins the
source activation hash, checkpoint Q weight, and the E4M3 input bytes. The
activation and weight use E8M0 scale codes **120** and **116**. The compiled
application's `region_041` program has SHA-256
`937f23a0074efb652d4b66ac704079f810d68f70fb97c68b809423883174e081`.
The [device profile](evidence/pi05-expert-q-real-profile-v1.json) records two
repeated complete-shape executions on pinned `npu_model` `47b8599`,
`numerics="rtl"`, with the VCS-calibrated `CurveMemoryBackend` and DMA curve
SHA-256 `282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.

| Quantity | First run | Repeat |
| --- | ---: | ---: |
| Device-model cycles | 7,421,545 | 7,421,518 |
| DMA activation load | 4,194,304 B | 4,194,304 B |
| DMA weight load | 4,194,304 B | 4,194,304 B |
| DMA output store | 262,144 B | 262,144 B |
| Useful MXU0 peak fraction | 1.380% | 1.380% |
| DRAM resource-bound fraction | 78.918% | 78.919% |

The physical program reloads activation and weight tiles, so DMA bytes exceed
logical E4M3 operand sizes (51,200 and 2,097,152 bytes respectively). DRAM is
the resource bound reported by the model. The two outputs are byte-identical;
the 27-cycle difference is 0.000364% of the first run. These are device-model
cycles, without host dispatch or RTL timing.

The [independent verifier](evidence/pi05-expert-q-real-verification-v1.json)
decodes every BF16 output cell, rechecks the operand/program/output hashes and
DMA accounting, and checks five selected MAC lanes against the pinned RTL FMA
arithmetic mirror. The source FP32 projection output has RMS **2.68879**.
E4M3 pack/unpack followed by ideal float GEMM has RMS error **0.01775** versus
the source (0.660%). The measured MXU0 output, after offline E8M0 rescale,
has RMS error **0.10378** versus source (3.860%) and **0.10074** versus the
format-only result. The largest source difference is **1.6142**. MXU0's
ordered BF16 accumulation appears to dominate the format error for this
operand, but five sampled RTL arithmetic checks do not prove every output
cell matches RTL. No RTL simulation was run.

## Reproduction

From this task's Merlin worktree, with the pinned source fixture and compiled
application already staged under the task's `$TMPDIR`:

```sh
PYTHONPATH="$TMPDIR/openpi_source/src" "$TMPDIR/pi05-venv/bin/python" \
  examples/atlas/whole-model/prepare_pi05_expert_q_operands.py \
  --source-report examples/atlas/whole-model/evidence/pi05-expert-checkpoint-source-v1.json \
  --source-fixture "$TMPDIR/pi05-expert-application-inputs-v1" \
  --openpi-source "$TMPDIR/openpi_source" \
  --npu-model-source "$TMPDIR/npu_model_source" \
  --out-dir "$TMPDIR/pi05-expert-q-real-operands-new"

"$TMPDIR/npu-venv/bin/python" \
  examples/atlas/whole-model/profile_complete_projection.py \
  --compiled "$TMPDIR/pi-one-layer-finite-mask-64m-app-v1/segments/region_041" \
  --out "$TMPDIR/pi05-expert-q-real-profile-new.json" \
  --fixture-name pi05_expert_q_real \
  --atlas-mlir-root ../atlas-mlir --merlin-root . \
  --model-root "$TMPDIR/npu_model_source" \
  --model-git-dir "$TMPDIR/npu-model-objects.git" \
  --repetitions 2 --max-cycles-per-launch 100000000 \
  --io-memory-bytes 67108864 \
  --real-projection-operands "$TMPDIR/pi05-expert-q-real-operands-new" \
  --real-projection-output-dir "$TMPDIR/pi05-expert-q-real-profile-output-new"

"$TMPDIR/npu-venv/bin/python" \
  examples/atlas/whole-model/verify_real_expert_q_receipt.py \
  --receipt "$TMPDIR/pi05-expert-q-real-profile-new.json" \
  --compiled "$TMPDIR/pi-one-layer-finite-mask-64m-app-v1/segments/region_041" \
  --operands "$TMPDIR/pi05-expert-q-real-operands-new" \
  --outputs "$TMPDIR/pi05-expert-q-real-profile-output-new" \
  --model-root "$TMPDIR/npu_model_source" \
  --out "$TMPDIR/pi05-expert-q-real-verification-new.json"
```

The remaining numerical question is whether a qualified MXU1 route improves
this projection with the *same* operand bits and a source-equivalent output.
Layer composition still needs correct attention softmax, scale and norm
contracts, actual RV64 host linkage, and a source-output comparison. The
generated application C currently compiles only to an RV64 object.
