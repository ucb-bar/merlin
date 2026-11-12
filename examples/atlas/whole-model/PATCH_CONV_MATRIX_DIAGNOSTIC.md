# π₀.₅ patch convolution: flattened matrix-body diagnostic

The pinned OpenPI SigLIP patch embedding processes three camera images of
shape `NCHW=(1,3,224,224)`. Its `14×14` kernel and stride produce
`(1,1152,16,16)`. One call has 256 nonoverlapping patches; flattening each
patch produces a matrix contraction with `(M,N,K)=(256,1152,588)`.

The [source identity probe](evidence/pi05-patch-matrix-source-identity-v1.json)
checks this decomposition against source `conv2d` using seeded FP32 operands:
`unfold → matrix multiply + bias` differs by at most `2.8611e-6` in output.
This checks algebra and layout, not Atlas execution or checkpoint accuracy.
The patch matrix has 602,112 FP32 bytes, equal to the source image's logical
bytes because the patches do not overlap. The source weights occupy 2,709,504
FP32 bytes and the output occupies 1,179,648 FP32 bytes. Those are logical
sizes, not measured DMA traffic.

The [compiler ablation](evidence/pi05-patch-matrix-ablation-v2.json) contains
13 selected cases: the source shape and one-axis changes to patch count,
output channels, or flattened reduction width. All compile through the
semantic matrix-body route, pass the instruction-stream check, and record
planned launches. The source shape plans 12 launches. A 238×238 image with
the same patch size increases M from 256 to 289 and plans 16; increasing
output channels to 1,280 plans 14; four input channels increase K to 784 and
plan 18. Local boundary cases such as M=255 and K=589 are matrix diagnostics
and are not valid square-image or whole-channel patch geometries.

The compiled operation starts from already flattened E4M3 operands. It does
not perform image-to-patch reordering, choose E8M0 scales, convert source FP32
inputs or weights, add bias, or run the rest of the vision encoder. Its planned
launch count is not a measured convolution latency. A source-equivalent Atlas
patch result will require those steps, real checkpoint operands and image
preprocessing, an output-error comparison, and measured host and device time.
The [public-image format probe](probe_pi05_vision_patch.py)
does use a real checkpoint patch weight and one public image, but evaluates
an ideal FP32 convolution after RTL FP8 pack/unpack; it is not this compiled
matrix program and is not representative calibration.

## Pinned model measurements

The [synthetic complete-shape receipt](evidence/pi05-patch-matrix-complete-v1.json)
checks all 12 `(128,192,588)` panels and the complete `(256,1152)` output with
two exact repeated samples after a warmup. An
[independent verifier](verify_complete_projection_receipt.py) checks the
program, fixture, panel order, memory guards, scalar FP8 output oracle, and
traffic counts. Both samples take **10,088,028 `npu_model` cycles** and transfer
**11,206,656 load bytes** plus **589,824 store bytes**. Activation and weight
loads are **5,603,328 bytes each**. Useful work divided by the selected MXU0
peak is **1.679%**; the DRAM resource lower bound is **79.17%** of measured
cycles. These are device-model counters for admitted sparse synthetic inputs,
with `numerics="rtl"` and the pinned VCS-calibrated memory curve, not RTL or
chip cycles.

Three valid one-axis convolution geometries were also run as **complete
synthetic matrix bodies**, each with a checked warmup and two identical
measured passes. M=289 takes 14,011,600 model cycles over 16 launches,
**38.89%** above the source matrix shape; N=1,280 takes 11,769,366 cycles
over 14 launches, **16.67%** above; K=784 takes 13,140,504 cycles over 18
launches, **30.26%** above. The M=289 discontinuity reflects whole-panel
tiling: a 12.9% larger M requires 33.3% more launches. Useful MXU0 peak
fractions are 1.364%, 1.599%, and 1.718% respectively, while the model's
DRAM resource lower bound remains about 79% of cycles. These are selected
geometries, not a continuous shape law or convolution timings. See the
[M variant](evidence/pi05-patch-matrix-m289-complete-v1.json),
[N variant](evidence/pi05-patch-matrix-n1280-complete-v1.json), and
[K variant](evidence/pi05-patch-matrix-k784-complete-v1.json).

One public camera image and its checkpoint patch weight were then packed into
the exact E4M3 matrix operands, with E8M0 codes 119 and 117. The
[first-panel receipt](evidence/pi05-patch-matrix-real-first-panel-v1.json)
checks real dense bytes on `(128,192,588)`. Its two measured passes both take
**840,669 model cycles**, with **466,944 bytes** of activation loads,
**466,944 bytes** of weight loads, and **49,152 bytes** of output stores. The
[independent output check](evidence/pi05-patch-matrix-real-first-panel-verification-v5.json)
reports **0.0873 RMS** and **1.456 maximum absolute error** versus source FP32
convolution on this panel after offline E8M0 rescale and bias. The same packed
operands agree with ideal format-only convolution to `2.4e-7` maximum, so the
larger compiled-body error comes from Atlas arithmetic. Six sampled output
lanes match the pinned RTL fused-MAC function bit for bit.

The [complete real matrix-body receipt](evidence/pi05-patch-matrix-real-complete-v1.json)
then measures all 12 panels for the same camera and checkpoint weight. Both
passes take **10,088,028 model cycles** with **11,206,656 load bytes** and
**589,824 store bytes**. The
[independent full-output check](evidence/pi05-patch-matrix-real-complete-verification-v1.json)
verifies all panel positions, guarded memory, repeated output hashes and eight
sampled RTL fused-MAC calculations. After offline E8M0 rescale and bias,
the complete matrix-body output has **0.05169 RMS** and **1.456 maximum
absolute error** versus source FP32 convolution. The ideal FP8 matrix dot
has **0.01650 RMS** versus that source; the measured body has **0.04819 RMS**
versus the ideal FP8 result. Across the 12 panels, RMS error versus source
ranges from **0.03091 to 0.08732**. The source output RMS is **0.96997**.
These numbers isolate the compiled matrix body and its numerical error; they
do not include device patch extraction, quantization, bias or vision-encoder
latency. Full-model accuracy has not been tested.

With the same first-panel program and camera, a one-step E8M0 sweep changed
only one operand scale at a time. Lowering the activation code from 119 to
118 raised measured RMS error versus source FP32 from **0.08732 to 0.13247**;
its ideal format-only RMS rose from **0.01795 to 0.08637**. Raising the
activation code to 120 or shifting the weight code from 117 to 116 or 118
left measured RMS near **0.08732** for this single image. All five first-panel
profiles took **840,669 model cycles** because their compiled program and
DMA counts match. The [scale preparation receipt](evidence/pi05-patch-matrix-real-scale-prepare-v1.json)
pins the checkpoint, image, codes and operand hashes; the meeting package
contains each model receipt and independent output check. This is a sensitivity
probe, not a representative calibration decision.

The [K-prefix arithmetic probe](evidence/pi05-patch-rtl-mac-prefix-v2.json)
traces 65 selected lanes from the first panel. Their scaled RMS error against
ideal FP8 dot products rises from **0.00123** at K=32 to **0.39947** at K=588
under MXU0's per-MAC BF16 rounding. A hypothetical MXU1 anchor accumulation
over 19 ordered tiles gives **0.00821 RMS** on those same 65 lanes in pinned
`npu_model` arithmetic. That selected-lane probe is an arithmetic calculation,
not a timed program. The selected lanes include a worst-error coordinate;
their RMS is not an estimate of the full panel's RMS.

## One real output tile: MXU0 and MXU1

The [MXU1 continuation probe](probe_patch_mxu1_continuation.py) emits a
hand-scheduled 19-step reduction for the first real `32×32` output tile. Its
355-word program passes `atlas-opt --verify-atlas-timing`; `atlas-emit` words
round-trip through the pinned `npu_model` ISA. The paired MXU0 program is the
native semantic compiler's 111-word diagnostic for the same `(32,32,588)`
tile. Both see **identical physical, head-padded E4M3 input bytes**, load
19,456 activation bytes and 19,456 weight bytes, and store 2,048 output
bytes. The native MXU0 output matches the first tile of the previously
measured full real panel. Each unit has its own instruction schedule.

Two exact repeated pinned-model runs take **35,063 cycles on MXU0** and
**35,018 cycles on MXU1**. After the same offline E8M0 rescale and bias,
source-FP32 RMS error is **0.03726** for MXU0 and **0.02098** for MXU1, a
**43.69% reduction on this tile**. RMS error versus the ideal FP8 matrix dot
is **0.03281** and **0.00617**, respectively. The
[independent verifier](verify_patch_mxu1_continuation.py) checks all 1,024
BF16 output cells against the pinned RTL arithmetic mirror with zero
mismatches, both repeated outputs, input hashes, DRAM traffic,
source/format references, and compiler-manifest identity. The
[receipt and replay files](evidence/pi05-patch-mxu-comparison-v3/probe.json)
and [verification report](evidence/pi05-patch-mxu-comparison-verification-v3.json)
are embedded in the meeting package. The modeled DRAM resource charge is
27,711 cycles for each, about 79% of their total modeled cycles.

This is **one tile**, not a selected MXU1 lowering of the full convolution.
The semantic compiler still selects MXU0 for the patch matrix body. The
comparison does not include patch extraction, quantization, bias execution,
host time, or the remaining vision encoder, and it was not run on RTL.

The [full real MXU1 matrix probe](probe_patch_mxu1_matrix.py) extends that
same hand-scheduled program to **all 288 output tiles** of the
`(256,1152,588)` matrix body, with two exact repeated `npu_model` passes.
The [independent verifier](verify_patch_mxu1_matrix.py) checks the full
294,912-cell BF16 output, every tile hash, all per-tile and aggregate DMA,
source and ideal-FP8 errors, and 1,440 selected output cells against the
pinned RTL arithmetic mirror. A separate [native input audit](verify_patch_mxu1_native_inputs.py)
uses the semantic compiler's complete MXU0 panel plan to confirm that **all
288 MXU1 tiles consume the identical physical E4M3 bytes** as the native
MXU0 body. The real operand files, compiled MXU0 panel artifact, both full
MXU1 outputs, [receipt](evidence/pi05-patch-mxu1-real-matrix-v1/matrix-body.json),
[verification](evidence/pi05-patch-mxu1-real-matrix-verification-v1.json),
and [input-equivalence report](evidence/pi05-patch-mxu1-native-input-equivalence-v1.json)
are retained for replay.

The complete MXU1 matrix body has **0.01727 RMS** and **0.12959 maximum
absolute error** versus the source FP32 convolution after the same offline
scale and bias. The native MXU0 body's corresponding errors are **0.05169**
and **1.45598**; full-output RMS falls **66.59%**, with all 12 panels
improving. Versus ideal FP8 matrix arithmetic, MXU1 has **0.00484 RMS**
compared with MXU0's **0.04819**. MXU1 transfers the same aggregate
**5,603,328 activation**, **5,603,328 weight**, and **589,824 output bytes**.
Its 288 tile launches sum to **10,085,184 model cycles**. The native MXU0
12-panel run takes **10,088,028 model cycles**. These totals use different
launch schedules and core lifetimes, so their 0.03% difference is not an
isolated MXU speed comparison. The controlled one-tile pair above is the
unit-level timing comparison. Neither route includes full convolution host
work or an RTL cycle measurement.

The same MXU1 program and pinned memory curve were also run on the
`cam_left_wrist` and `cam_right_wrist` images from the **same** public
observation. Both use the same checkpoint patch weight, E8M0 codes 119/117,
and 288 complete output tiles. Independent full-output verifiers checked all
294,912 BF16 cells and 1,440 sampled RTL arithmetic-mirror cells per camera,
with zero sampled mismatches. Two model runs agree byte for byte and each sum
to **10,085,184 cycles** for either image. Source-FP32 RMS errors after offline
scale and bias are **0.01759** and **0.01765**, compared with **0.01727** for
`cam_high`; ideal FP8 RMS errors are **0.01681**, **0.01686**, and **0.01650**,
respectively. The [left](evidence/pi05-patch-left-mxu1-full-v1/matrix-body.json)
and [right](evidence/pi05-patch-right-mxu1-full-v1/matrix-body.json) receipts,
their independent verifications, exact operands, and repeated outputs are
retained in the meeting package. Three images from one dataset row are an
operand variation check, not representative scale calibration. This remains
a device matrix-body measurement, without timed patch extraction,
quantization, bias, the vision encoder, or RTL.

With the managed task's pinned `npu_model` interpreter and source, replay
the complete MXU1 matrix body from the retained package inputs using fresh
task-local paths:

```sh
../.tmp/npu-venv/bin/python examples/atlas/whole-model/probe_patch_mxu1_matrix.py \
  --operands examples/atlas/whole-model/evidence/pi05-patch-mxu1-real-matrix-v1/operands \
  --tile-bundle examples/atlas/whole-model/evidence/pi05-patch-mxu-comparison-v3 \
  --atlas-source ../atlas-mlir --model-root ../.tmp/npu_model_source \
  --model-git-dir ../.tmp/npu-model-objects.git \
  --out ../.tmp/new-mxu1-real-patch-matrix
../.tmp/npu-venv/bin/python examples/atlas/whole-model/verify_patch_mxu1_matrix.py \
  --probe ../.tmp/new-mxu1-real-patch-matrix \
  --operands examples/atlas/whole-model/evidence/pi05-patch-mxu1-real-matrix-v1/operands \
  --tile-bundle examples/atlas/whole-model/evidence/pi05-patch-mxu-comparison-v3 \
  --atlas-source ../atlas-mlir --out ../.tmp/new-mxu1-real-patch-matrix-verification.json
```

The first command runs 288 tiles twice and checks the full output. Add
`--max-tiles 4` for a short replay that checks the first four tiles only.

A first-panel [RTL fixture audit](evidence/pi05-patch-real-rtl-fixture-audit-v1.json)
seals the exact compiled program, 95 staged 2,048-byte input chunks, and
24,576 expected BF16 output cells from the repeated real `npu_model` run.
The atlas-mlir RTL runner accepts its v3 fixture format and confirms the
fixture identity. **RTL was not run**: this task lacks a Verilator executable,
Scala dependency and ScalaTest classpaths, the Scala compiler and Chisel
plugin, and initialized Atlas RTL submodules. The source RTL checkout matches
the runner's pinned revision `0079c054`. No RTL cycles or same-program RTL
output comparison are inferred from the fixture.

Reproduce the source identity and compiler cases from the managed task's
`merlin/` worktree, with fresh task-local output paths:

```sh
../.tmp/pi05-venv/bin/python \
  examples/atlas/whole-model/probe_patch_conv_matrix_identity.py \
  --openpi-source ../.tmp/openpi_source \
  --out ../.tmp/new-patch-matrix-identity.json
ATLAS_OOT_BIN_DIR=../.tmp/atlas-build/bin \
  PYTHONPATH=src:../atlas-mlir/python ../.tmp/venv/bin/python \
  examples/atlas/whole-model/ablate_patch_conv_matrix.py \
  --demand ../.tmp/atlas-shape-demand/shape-demand.json \
  --snapshot ../.tmp/shape-sweep-postfrontend-v4/snapshot \
  --atlas-source ../atlas-mlir --atlas-bin ../.tmp/atlas-build/bin \
  --out ../.tmp/new-patch-matrix-ablation
```
