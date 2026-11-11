# Profiled compiler gate K32 image

This is the source-derived pretrained gate K32 resident image compiled by
Merlin's `--atlas-bringup-no-dram` route and the registered Atlas pipeline
with optional `--bringup-profile-kernel-cycles`. The image is 188 bytes,
SHA-256 `ed63e3e00061fb15e27f9ccbf2c3fcdf61b9979dbd24db7f1b07538d466bfaf6`.
It uses no DMA or DRAM and has the same 1 MiB VMEM result as the unprofiled
164-byte image `8a63013966ab7ec9a146bf054167434a0970353289b67168e246202cf6904d8a`.

The compiler inserts a `C00` start snapshot and writes the modulo-2^32
kernel cycle delta to DBG1/C11 after `atlas.complete`. DBG0/C10 remains the
completion signal. A board runner should clear `C01` before launch, wait for
ECALL status `C02=5`, then read DBG1/C11 and the retired count in C01. A
JTAG bracket around C00 cannot measure kernel cycles because C00 runs while
Atlas is halted. This fixture has **not** run on the board.

The pinned RTL-numerics model ran two random-state seeds on the full 1 MiB
VMEM and matched the independent ordered MXU0/VPU target oracle exactly:
481 total simulation cycles, DBG1 delta **474** cycles, C01 **46** retired
instructions, DBG0 completion `1`, zero DMA. The extra six profiler
instructions explain the difference from the unprofiled model's 475 total
cycles and 40 retired instructions. The DBG1 interval has a different
measurement boundary from total model cycles; it includes in-program snapshots
and completed engine work, but ends before the final DBG1 write and ECALL.

To regenerate from a task with a clean selected Atlas source and built
`atlas-opt`/`atlas-emit`, run from Merlin's root using fresh output paths:

```sh
PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --bringup-profile-kernel-cycles \
  --workload smolvla-gate32-k32 \
  --bringup-compiler-bin "$ATLAS_BIN" \
  --bringup-compiler-source "$ATLAS_SOURCE" \
  --output "$TMPDIR/profiled-gate-k32" --json

PYTHONPATH=src:"$ATLAS_SOURCE":"$NPU_MODEL_ROOT" python \
  examples/atlas/whole-model/profile_gate_virtual_compiled.py \
  --compiled-dir "$TMPDIR/profiled-gate-k32" \
  --fixture-npz examples/atlas/whole-model/fixtures/gate32_full_k720/tile.npz \
  --atlas-source "$ATLAS_SOURCE" \
  --model-root "$NPU_MODEL_ROOT" --model-git-dir "$NPU_MODEL_GIT_DIR" \
  --out "$TMPDIR/profiled-gate-k32/model-receipt.json"
```

The compile receipt records the exact compiler revision and binary hash.
A different clean cherry-pick or tool build can change that receipt's hash;
compare the program SHA and model measurements when reproducing it.
