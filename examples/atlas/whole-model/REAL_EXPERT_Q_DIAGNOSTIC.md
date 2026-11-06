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

## Full matrix MXU1 numerical diagnostic

A hand-scheduled MXU1 continuation ran the **same real E4M3 physical input
bytes** as the native MXU0 application across all 128 output tiles. The
[full matrix receipt](evidence/pi05-expert-q-mxu1-full-v1.json) pins the
program, 128 tile outputs, two repeated runs, and aggregate DMA. The
[independent verifier](evidence/pi05-expert-q-mxu1-full-verification-v1.json)
rechecked the complete output, physical inputs, every tile hash and error,
and 640 selected BF16 output cells against the pinned RTL arithmetic mirror.
It found **128/128 tiles** with lower source RMS error on MXU1.

| Quantity | Native semantic MXU0 | Hand-scheduled MXU1 |
| --- | ---: | ---: |
| Complete projection source RMS error | 0.10378 | 0.02307 |
| Maximum absolute source error | 1.61420 | 0.28667 |
| Activation/weight loads | 4,194,304 / 4,194,304 B | 4,194,304 / 4,194,304 B |
| Output stores | 262,144 B | 262,144 B |
| Aggregate model cycles, first run | 7,421,545 | 7,410,048 |
| Host launches | One persistent program | 128 fresh tile programs |

The full-projection RMS error falls **77.77%** for this seeded operand. The
MXU1 sum of tile cycles is close to the native MXU0 program cycle count, but
the launch schedules differ; it is not an isolated unit-speed comparison or
a semantic compiler selection result. It excludes RV64 host dispatch,
downstream attention operations, RTL timing, and layer-level error propagation.

## Reproduction

From this task's Merlin worktree, with the pinned source fixture and compiled
application already staged under the task's `$TMPDIR`:

```sh
PYTHONPATH="$TMPDIR/openpi_source/src" "$TMPDIR/pi05-venv/bin/python" \
  examples/atlas/whole-model/prepare_pi05_expert_projection_operands.py \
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

Reproduce the full MXU1 diagnostic after preparing the Q operands:

```sh
"$TMPDIR/npu-venv/bin/python" \
  examples/atlas/whole-model/probe_pi05_expert_q_mxu1_full.py \
  --operands "$TMPDIR/pi05-expert-q-real-operands-new" \
  --native-compiled "$TMPDIR/pi-one-layer-finite-mask-64m-app-v1/segments/region_041" \
  --native-output "$TMPDIR/pi05-expert-q-real-profile-output-new/sample-00.bin" \
  --atlas-bin "$TMPDIR/atlas-build/bin" --atlas-source ../atlas-mlir \
  --merlin-root . --model-root "$TMPDIR/npu_model_source" \
  --model-git-dir "$TMPDIR/npu-model-objects.git" \
  --out "$TMPDIR/pi05-expert-q-mxu1-full-new"

"$TMPDIR/npu-venv/bin/python" \
  examples/atlas/whole-model/verify_pi05_expert_q_mxu1_full.py \
  --matrix "$TMPDIR/pi05-expert-q-mxu1-full-new" \
  --operands "$TMPDIR/pi05-expert-q-real-operands-new" \
  --native-compiled "$TMPDIR/pi-one-layer-finite-mask-64m-app-v1/segments/region_041" \
  --native-profile "$TMPDIR/pi05-expert-q-real-profile-new.json" \
  --native-output "$TMPDIR/pi05-expert-q-real-profile-output-new/sample-00.bin" \
  --atlas-source ../atlas-mlir \
  --out "$TMPDIR/pi05-expert-q-mxu1-full-verification-new.json"
```

The remaining implementation question is whether the semantic compiler can
select a numerically qualified MXU1 route for this projection. Layer
composition still needs correct attention softmax, scale and norm
contracts, actual RV64 host linkage, and a source-output comparison. The
generated application C currently compiles only to an RV64 object.
