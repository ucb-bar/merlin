# Compiler-generated M50×N128 gate ablation

This compares three one-flag Merlin/Atlas-MLIR programs for the same pretrained
SmolVLA expert gate source slice. The source fixture is
`fixtures/gate_full_m50n2048/tile.npz` (SHA-256
`cf5c9d8dc2a265ace5704213b70304761de7f3f13106aa86fef87bd057bb58f5`).
Each program covers 50 valid rows, 128 columns, and all 720 reduction values.
Activations are BF16 on input, packed by the Atlas VPU with E8M0 code 122;
the pinned FP8 weights are immutable VMEM inputs. No numerical intermediate
returns to the host. All three use `--atlas-bringup-no-dram` and the registered
19-pass `--atlas-compile` pipeline, fit the 1 MiB/64 KiB bringup admission,
and emit no DMA or target DRAM access.

| Program | Model cycles | Instructions | Valid MAC/cycle | MXU0/MXU1/VPU engine duty | IMEM |
| --- | ---: | ---: | ---: | --- | ---: |
| [Ungrouped mixed](fixtures/gate_virtual_m64n128_mixed_k720/model_receipt.json) | 56,619 | 41,879 | 81.39 | 18.51% / 11.01% / 6.76% | 14,752 B |
| [Two N64 groups, MXU0 only](fixtures/gate_virtual_m64n128_group2_k720/model_receipt.json) | 22,889 | 2,885 | 201.32 | 78.38% / 13.46% / 55.76% | 11,544 B |
| [Two N64 groups, mixed MXUs](fixtures/gate_virtual_m64n128_mixed_group2_k720/model_receipt.json) | **20,117** | 2,849 | **229.06** | 75.02% / 31.75% / 63.45% | 11,400 B |

Grouping finishes and stores each pair of N tiles before computing the next
pair. It repacks the source activation for the second pair, trading extra VPU
pack work for fewer live matrix accumulators and a shorter compiled program.
The grouped mixed program is **2.81× faster in modeled compute cycles** than
the ungrouped mixed program, with identical eight output-tile hashes and
identical FP32-source error (MAE 0.01886, maximum absolute error 0.18848).
Its model histogram has 2,992 cycles where MXU0, MXU1, and VPU are busy
together, 8,580 MXU0–VPU overlap cycles, and 5,728 MXU1–VPU overlap cycles.
The histogram sums to the exact 20,117-cycle execution window. Only 717
cycles have all three units idle, compared with 43,109 in the ungrouped case.

The all-MXU0 grouped program is a source-shape control. The grouped mixed
program is 12.1% faster than that control in the model, but MXU1 uses its
own target arithmetic, so their output bits and FP32 error differ. The
all-MXU0 image can still report nonzero MXU1 **busy** from compiler relayout;
it has zero useful MXU1 matmuls. Busy duty is not productive utilization.
For the grouped mixed program, each MXU produces 2,304,000 valid MACs, or
11.18% of a 32×32 MAC/cycle peak across the full execution window. This
remains well below the 70–80% productive-utilization goal.

Each committed fixture contains its semantic request, virtual IR, source and
compile receipts, binary, and two-seed model receipt. The profiler checks
every output against an independent unit-specific arithmetic oracle and all
VMEM bytes outside the compiler's declared 2 KiB PACK scratch. The scratch
contents differ between schedules; they are not model outputs. The report's
`000`–`111` histogram bit order is MXU0, MXU1, VPU, sampled once per model
target cycle from program start through drained ECALL. This window is wider
than the physical board's DBG1 interval, which excludes its epilogue.

To reproduce one case, compile from the Merlin worktree with the selected
Atlas-MLIR tools and then pass the fresh output to
`profile_gate_m64n64_virtual_compiled.py` with `--n-tiles 4`, the pinned
fixture, model source and Git revision. Add `--mixed-units` for either mixed
case and `--n-group-tiles 2` for either grouped case. The one-flag workload
names are `smolvla-gate-m50n128-mixed-k720`,
`smolvla-gate-m50n128-group2-k720`, and
`smolvla-gate-m50n128-mixed-group2-k720`. Use a fresh output directory for
each compile and model receipt.

These are **npu-model predictions**, not physical or FireSim measurements.
The no-DRAM model has no transfer latency here. A future FireSim DDR3 run is
a distinct memory scenario and must use its own calibrated timing model.
