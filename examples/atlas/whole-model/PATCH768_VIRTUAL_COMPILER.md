# Compiler-generated pretrained patch Conv2d K768 tile

`emit_patch768_virtual.py` consumes the Model2MLIR `patch768_mxu0` capture
of the pretrained SmolVLA vision patch Conv2d weights and a seeded source
image. It verifies every captured array hash, builds a Merlin semantic
request, and emits Atlas **virtual** IR with 24 distinct K32 BF16 activation
panels, 24 E4M3 weight panels, E8M0 activation code 120, MXU0 accumulation,
BF16 VPU scale by 2^-18 and source bias addition. The image patch gather
that produced the BF16 panels is captured input, not part of this program.
The program performs the whole K768 reduction and bias for one M32×N32
output tile. The full Conv2d is M1024×N768×K768 and needs further spatial
and output-channel tiles plus image/weight staging.

The one mode flag `--atlas-bringup-no-dram` selects the pinned Sophia Lake
target and sends the source-derived virtual program through Atlas-MLIR's
registered optimized `--atlas-compile` pipeline. The generated image is
2,480 bytes, has no DRAM boundary or DMA instruction, and uses 77,824 bytes
of pinned resident inputs/output inside the current bank-2 frame. The
compiler receipt pins Atlas-MLIR revision `55fe49e`, selected RTL
`0079c0541111197741a231c002e3843fa6f545b2`, source and image hashes.
With the sibling Model2MLIR fixture available, the workload can be compiled
from its source capture using the mode flag directly; no separate virtual-IR
argument is required.

Two pinned RTL-numerics `npu_model` runs matched an independent scalar
`fma_bits` MXU0 accumulation followed by RTL BF16 VPU multiply/add, and
matched **every byte of the 1 MiB VMEM** including inputs and guards.
The model took 3,714 cycles and retired 619 instructions, with zero DMA.
MXU0/VPU complete-interval busy duty was 85.57%/91.25%; 786,432 useful
MACs give 211.75 useful MACs/cycle. The source fixture's ordinary BF16
round-to-nearest reference differs in 291 output words because the selected
MXU0 custom FMA and VPU addition have different rounding; that reference
is not used as the RTL acceptance oracle.

The older hand-generated raw-strip gather tile took 68,082 modeled cycles
including a scalar device gather. This compiled 3,714-cycle result starts
after im2col panel formation, so those times are not equivalent end-to-end
Conv2d latencies. The new read-only resident raw-input ABI is the next step
for compiling patch gathering on Atlas. No board run is claimed.

## Reproduce

From the Merlin task worktree, write all temporary outputs in the task
`.tmp/`. With `PYTHONPATH=src` and the task's `atlas-opt`/`atlas-emit` on
`PATH`:

```sh
python -m merlin.compile_cli --atlas-bringup-no-dram \
  --workload smolvla-patch-conv-k768-tile \
  --output ../.tmp/patch768-compiled --run none --json
```

The corresponding source and virtual IR are written under that output
directory. To supply or inspect a particular source graph before compiling,
the same pipeline also accepts an explicit virtual IR and matching receipt:

```sh
python examples/atlas/whole-model/emit_patch768_virtual.py \
  --fixture-npz ../model2mlir/workloads/smolvla/fixtures/patch768_mxu0/panel.npz \
  --fixture-receipt ../model2mlir/workloads/smolvla/fixtures/patch768_mxu0/receipt.json \
  --out-dir ../.tmp/patch768-source

python -m merlin.compile_cli --atlas-bringup-no-dram \
  --workload smolvla-patch-conv-k768-tile \
  --bringup-virtual-ir ../.tmp/patch768-source/virtual.mlir \
  --bringup-source-receipt ../.tmp/patch768-source/receipt.json \
  --output ../.tmp/patch768-explicit-compiled --run none --json
```

`profile_patch768_virtual_compiled.py` takes that compiled directory,
source fixture, selected Atlas inventory, and pinned `npu_model` source
and Git directory; it checks the full VMEM twice and writes a model receipt.
The frozen request, virtual/compiled IR, program, compiler receipt, and
model receipt are in `fixtures/patch_virtual_k768/`.
