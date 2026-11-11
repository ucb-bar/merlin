# Resident Conv2d patch gather: first K32 panel

`emit_patch32_resident_gather_virtual.py` turns the source-captured SmolVLA
patch-embedding contract into `patch32_resident_gather_virtual.mlir`. The
registered Atlas `--atlas-compile` pipeline lowers the resulting `func.func`
with `atlas.virtual_*` operations to a 320-byte, zero-DMA image. The image
loads a pinned raw BF16 image strip from VMEM, initializes a BF16 scratch
panel, copies the 512 bounded words on Atlas, packs with VPU E8M0 code 120,
uses MXU0 with the captured FP8 weights, restores the `2^-18` scale, and
saves the BF16 partial output. This is one 32×32×32 contraction; bias belongs
after the complete K768 reduction.

The first 32 flattened kernel positions cover two rows of channel zero for
32 adjacent, nonoverlapping 16×16 patches. Those source rows happen to have
the **same byte order** as the physical Atlas BF16 panel. This case proves
the resident raw-input and compiler-generated indexed load/store path, but
does not prove a general im2col permutation. The source image is a seeded
synthetic model-ready input; the patch weights come from the pinned SmolVLA
checkpoint. No board was used.

The frozen [receipt](patch32_resident_gather_receipt.json) binds the capture,
Merlin emitter, virtual source, Atlas compiler binaries/source, selected RTL,
and pinned npu_model. The 5,120-byte
[target](patch32_resident_gather_target.bin) contains the independent BF16
gathered panel, FP8 pack and BF16 partial output. Two model runs exactly
matched those three arrays and the entire 1 MiB VMEM target image. The raw
input, all guards, and compiler PACK scratch stayed unchanged. Both runs took
10,414 C00 cycles and retired 9,791 C01 instructions. MXU0 and VPU were busy
133 and 264 cycles respectively (1.28% and 2.54% of total cycles); the
512-word scalar gather dominates this small panel.

The resident slots are at VMEM byte addresses `0x84000` (raw input, 2,048 B),
`0x84800` (BF16 scratch, 2,048 B), `0x85000` (FP8 weight, 1,024 B), `0x85400`
(FP8 pack, 1,024 B), and `0x85800` (BF16 output, 2,048 B). They are disjoint,
inside the current bank-2 resident frame, and far below the 1 MiB VMEM
limit. The image is below the 64 KiB practical bringup IMEM cap; the selected
Atlas compiler has 128 KiB physical IMEM. The current fixed resident frame is a
compiler limitation for larger layers, independent of physical capacity.

To regenerate the virtual source and rerun the model proof, use the fixture
`workloads/smolvla/fixtures/patch32_mxu0/{panel.npz,receipt.json}` from the
Model2MLIR task. The profiler checks generated-source equality before
compiling and fails on a changed capture or dirty compiler/model source.

```sh
python examples/atlas/whole-model/emit_patch32_resident_gather_virtual.py \
  --fixture-receipt "$PATCH_FIXTURE/receipt.json" \
  --out "$TMPDIR/patch32_resident_gather_virtual.mlir"
cmp "$TMPDIR/patch32_resident_gather_virtual.mlir" \
  examples/atlas/whole-model/patch32_resident_gather_virtual.mlir
PYTHONPATH="$NPU_MODEL_ROOT:$ATLAS_ROOT" "$MODEL_PYTHON" \
  examples/atlas/whole-model/profile_patch32_resident_gather_virtual.py \
  --fixture-npz "$PATCH_FIXTURE/panel.npz" \
  --fixture-receipt "$PATCH_FIXTURE/receipt.json" \
  --atlas-bin "$ATLAS_BIN" --model-root "$NPU_MODEL_ROOT" \
  --target "$TMPDIR/patch32_resident_gather_target.bin" \
  --out "$TMPDIR/patch32_resident_gather_receipt.json"
```
