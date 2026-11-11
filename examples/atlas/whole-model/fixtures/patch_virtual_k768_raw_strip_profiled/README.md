# Profiled raw-strip patch Conv K768

Merlin's `--atlas-bringup-no-dram --bringup-profile-kernel-cycles` route and
the registered Atlas pipeline compile the pretrained SmolVLA patch Conv
first 32 adjacent patches × first 32 filters × full K768 reduction. The
source BF16 `3×16×512` strip is an exact zero-copy alias of all 24 K32
activation panels in VMEM. TorchAO E4M3 weight code 116, Atlas VPU activation
code 120, ordered MXU0 accumulation, BF16 scale `2^-18`, and source bias are
preserved. The initial FP32→BF16 cast and channel-strip selection are host
ingress; no intermediate panel is sent back to the host.

The compiler image is **2,504 bytes**, SHA-256
`72efc46ed94e0770e779d81bc3102554789f47bb4a5e044f2be1e2b2671ba1e2`.
It uses no DMA or DRAM and fits 64 KiB IMEM and 1 MiB VMEM. Two pinned RTL
model runs matched the independent ordered MXU0/VPU oracle and all 1 MiB of
VMEM. They measured **3,713 in-program DBG1 cycles**, **625 retired
instructions**, and 3,720 complete model cycles. Modeled MXU0/VPU busy time
is 3,178/3,389 cycles (85.43%/91.10% of the complete model interval).
Those fractions are engine busy time, not physical per-unit occupancy or
nominal useful-MAC peak utilization.

The [physical board candidate](../../COMPILER_PATCH_K768_RAW_STRIP_PROFILED_BOARD_RUNNER.md)
uses this exact image and source-bound payload. This fixture has **not** been
run on the physical board.

To regenerate the compiler/model receipt from the managed Merlin task, set
`ATLAS_BIN`, `ATLAS_SOURCE`, `NPU_MODEL_ROOT`, and `NPU_MODEL_GIT_DIR` to the
pinned local paths, then use fresh task-local `$TMPDIR` outputs:

```sh
PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --bringup-profile-kernel-cycles \
  --workload smolvla-patch-conv-k768-raw-strip \
  --bringup-compiler-bin "$ATLAS_BIN" --bringup-compiler-source "$ATLAS_SOURCE" \
  --output "$TMPDIR/profiled-patch-k768" --json

PYTHONPATH=src:"$ATLAS_SOURCE":"$NPU_MODEL_ROOT" python \
  examples/atlas/whole-model/profile_patch768_virtual_compiled.py \
  --raw-strip --compiled-dir "$TMPDIR/profiled-patch-k768" \
  --fixture-npz ../model2mlir/workloads/smolvla/fixtures/patch768_mxu0/panel.npz \
  --atlas-source "$ATLAS_SOURCE" --model-root "$NPU_MODEL_ROOT" \
  --model-git-dir "$NPU_MODEL_GIT_DIR" \
  --out "$TMPDIR/profiled-patch-k768/model-receipt.json"
```
