# Full pretrained expert gate shape

The source-bound [first-case inventory](../../../../model2mlir/workloads/smolvla/first_cases.json)
records the expert layer-0 gate projection as M=50, N=2048, K=720. A
shape-only native compile through Merlin and Atlas-MLIR emitted one 584-byte
program and a ten-launch tiling plan. The [receipt](evidence/smolvla-full-gate-shape-v1.json)
records a 241,664-byte per-launch live I/O footprint inside the selected
256 KiB device I/O window.

This does **not** mean the complete projection is ready for the board. The
compiled program uses external DRAM-backed DMA, while the current SoC test
path uses only VMEM. The full FP8 weight alone is 2048×720 = 1,474,560
bytes, larger than the tentative 1 MiB VMEM budget; it needs explicit
banking or streaming, with arithmetic and intermediate values kept on Atlas.
The one 32×32×32 tile that passed on the board is a separate hand-scheduled
VMEM program. Complete-projection weight staging, numerical accuracy,
latency, and MXU/VPU utilization remain unmeasured.

`compile_smolvla_gate_shape.py` reproduces the compile from a current
first-case JSON, source-matched native snapshot, Atlas source/build, and a
fresh task-local output directory. It checks the recorded Linear input and
output geometry before compiling.
