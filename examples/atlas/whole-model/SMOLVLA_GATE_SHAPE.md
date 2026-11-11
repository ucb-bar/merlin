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

A newer [VMEM banking capacity plan](evidence/smolvla-gate-vmem-bank896-plan-v1.json)
checks the exact captured M50×N2048×K720 geometry with K padded to 736.
Holding the complete BF16 input and output, one immutable FP8 weight bank of
**896 output columns**, 8 KiB of reserved constants, and 32 KiB of device scratch uses
VMEM through byte `983,043`, leaving **65,532 bytes** under the conservative
1 MiB cap. Three immutable-weight phases cover columns 0–895, 896–1791,
and 1792–2047. A 1,024-column bank with the same scratch budget is refused
at 1,077,252 bytes. This is a **capacity plan only**: the weight transport
between phases, complete K720 device accumulation, all M/N tiles, and bias
have not run. Outputs would stay in VMEM; no numerical intermediate is
budgeted for a host round trip. `plan_smolvla_gate_vmem_only.py` reproduces
the plan and the capacity refusal from the pinned `first_cases.json`.

`compile_smolvla_gate_shape.py` reproduces the compile from a current
first-case JSON, source-matched native snapshot, Atlas source/build, and a
fresh task-local output directory. It checks the recorded Linear input and
output geometry before compiling.
