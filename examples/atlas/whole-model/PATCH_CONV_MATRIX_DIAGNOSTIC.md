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

One public camera image and its checkpoint patch weight were then packed into
the exact E4M3 matrix operands, with E8M0 codes 119 and 117. The
[first-panel receipt](evidence/pi05-patch-matrix-real-first-panel-v1.json)
checks real dense bytes on `(128,192,588)`. Its two measured passes both take
**840,669 model cycles**, with **466,944 bytes** of activation loads,
**466,944 bytes** of weight loads, and **49,152 bytes** of output stores. The
[independent output check](evidence/pi05-patch-matrix-real-first-panel-verification-v1.json)
reports **0.0873 RMS** and **1.456 maximum absolute error** versus source FP32
convolution on this panel after offline E8M0 rescale and bias. The same packed
operands agree with ideal format-only convolution to `2.4e-7` maximum, so the
larger compiled-body error comes from Atlas arithmetic. Six sampled output
lanes match the pinned RTL fused-MAC function bit for bit.

The [K-prefix arithmetic probe](evidence/pi05-patch-rtl-mac-prefix-v1.json)
traces 65 selected lanes from the first panel. Their scaled RMS error against
ideal FP8 dot products rises from **0.00123** at K=32 to **0.39947** at K=588
under MXU0's per-MAC BF16 rounding. A hypothetical MXU1 anchor accumulation
over 19 ordered tiles gives **0.00821 RMS** on those same 65 lanes in pinned
`npu_model` arithmetic. MXU1 continuation has no compiled, qualified program
or timing receipt here. The selected lanes include a worst-error coordinate;
their RMS is not an estimate of the full panel's RMS.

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
