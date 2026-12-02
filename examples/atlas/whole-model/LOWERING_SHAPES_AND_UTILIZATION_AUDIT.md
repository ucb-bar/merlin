# Atlas lowering, shape sweeps, and modeled utilization

**Latest selected-scale diagnostic (2026-11-06):** the retained
`../.tmp/pi05-rtlpack-application-v4` source has 201 semantic nodes after
30 dead computations are removed and lowers to 149 regions: 101 host C,
12 MXU0, and 36 VPU. The current [149-row region audit](evidence/pi05-selected-lowering-audit.csv)
and [flow figure](evidence/pi05_selected_region_flow.png) supersede the
231-node/179-region snapshot described below. The
[selected-scale projection report](evidence/pi05_selected_projections.md)
contains the latest real-weight component measurements. Earlier tables in
this document retain their original artifact scope and should not be read as
the selected-scale application's placement.

This audit uses the retained [presentation package](../../../out/artifacts/presentation/atlas/v1/presentation_atlas_v1_20261106T172928Z_4d9453d/INDEX.md) and the generated π₀.₅ expert-layer application at `../.tmp/pi05-global311-application-v4`. The package contains four captured FX graphs, their operation and shape inventories, the compile receipts, and measured `npu_model` receipts. An FX call is one exported graph operation. A **region** is an ordered piece of a semantic request that Merlin assigns to host C or one Atlas program. A **device program** is the encoded Atlas instruction stream. These counts have different denominators.

## Where operations lower

The four FX graphs contain **11,247 calls**: Gemma prefill 2,791, Gemma decode 3,032, π₀.₅ prefix 3,498, and π₀.₅ denoise step 1,926. This is a model inventory, not a claim that 11,247 calls execute on Atlas. The current application artifact is **one π₀.₅ expert layer**, whose semantic request has **231 nodes** and whose partition has **179 ordered regions**. The direct [region audit script](audit_generated_lowering.py) writes one CSV row per region with its source operation and shape, source request, virtual MLIR, machine MLIR, binary hash, selected compute unit, and ELF inclusion flag. Its retained output is `../.tmp/pi05-global311-lowering-audit-v1.csv`.

The presentation groups the captured FX calls by their recorded `family` strings: GEMM 1,148; attention matrix/SDPA 257; shape or copy calls 4,934; elementwise calls 3,236; normalization or softmax calls 828; and remaining calls 844. These groups sum to 11,247. “Remaining” includes metadata assertions, embedding, dropout, and other exported operations; it is not a device placement. The exact `family`, input/output shapes, source dtype, and model phase remain in `operations.csv`, and `layers.csv` retains each layer-phase row.

| Placement in the generated expert layer | Regions | Exact source output operations |
| --- | ---: | --- |
| Host C | 131 | reshape 73, gather 33, transpose 15, concat 5, other scalar operations 5 |
| MXU0 | 12 | `source_f32_matmul_unqualified` 12 |
| VPU | 36 | pointwise 28, math 5, reduction 2, masked softmax 1 |
| MXU1, XLU | 0 | No region selected these units in this application. |

The layout pass now folds nine weight transposes into the source matmul RHS
index maps and bypasses 21 exact identity gathers. A fresh compile at
`../.tmp/pi05-global311-layout-fold-v5` has **201 source nodes and 149
regions**: 101 host and the same 48 accelerator regions. The host regions are
reshape 73, gather 12, transpose 6, concat 5, and five scalar regions. All
48 device binaries have the same ordered SHA-256 hashes as the original
application. The removed host copies described 116.39 MiB of output buffers,
or 232.78 MiB of nominal read plus write traffic; these are static byte
counts, not measured DRAM traffic or latency. The new Q FP8 weight conversion
reads the original `N×K` weight directly with `source+(row*1024u+col)`;
the earlier conversion read a transposed temporary with
`source+(col*2048u+row)`. Source preparation receipts replay both rewrites.
For the Q weight, the old and new generated C conversion functions were
compiled and run on the same seeded 2048×1024 F32 weight (with the old path
given its contiguous transpose). All **2,097,152 FP8 output bytes** matched;
both functions returned success and SHA-256
`ae22141808f2e3db487c22c91ccb8846b181c22aaf3de077f10bf609d88c36c8`.

For example, region 041 starts at a source `f32` Q projection with result shape **50×2048**, input shape **50×1024**, and weight shape **1024×2048**. Merlin's diagnostic precision plan converts the inputs to finite-normal FP8 E4M3 at scale exponents +3 and +11, with BF16 output restored at −14. `source-request.json` records a semantic `matmul`. `atlas-virtual.mlir` tiles the operation at 32×32×32 and contains `atlas.virtual_dma_load_fp8`, `atlas.virtual_mxu_load_weight {unit = 0}`, `atlas.virtual_mxu_accumulate`, `atlas.virtual_mxu_readout_bf16`, and `atlas.virtual_dma_store_bf16`. `atlas-opt --atlas-compile` materializes boundary DMA, schedules and spills virtual values, lowers to machine operations, inserts waits, and checks the timed instruction stream. `atlas-machine.mlir` and `physical-program.json` contain the resulting `atlas.dma`, `atlas.vload`, `atlas.mxu_push`, `atlas.mxu_matmul`, `atlas.mxu_pop`, `atlas.vstore`, control, and wait operations. `atlas-emit` writes the **148-word** `program.bin`; generated C dispatch packs the inputs and launches that program. The 148-word program contains loops; word count does not equal the number of executed instructions or tiles. Region 117 takes a masked softmax source output of shape **1×8×50×1018** through semantic `masked_softmax` to VPU binary, reduction, and unary operations and a **6,166-word** program.

The expert-layer application is a **diagnostic compile**. The retained manifest marks its regions as unexecuted and not included in an ELF. Separate program receipts execute selected real-value regions; they do not establish a connected source-equivalent layer or model run. Gemma prefill/decode compilation still rejects an unqualified source `f32 tanh`; the full π₀.₅ request still rejects a `func.call` boundary. The measured layer-phase count remains **0/122**.

### Host layout operations are current placements, not hardware requirements

The [host layout audit](audit_host_layout_regions.py) checks every generated host C implementation against the retained source request. All 73 `reshape` nodes preserve element count and dtype, but the current generated C copies each output. All 33 `gather` nodes have one input and a static affine index map—**none has a runtime index tensor**. Their maps comprise 21 exact identities, 10 fixed slices, and two broadcasts. The 15 `transpose` nodes and five `concat` nodes also materialize outputs in C.

| Host operation | Regions | Output MiB materialized | Nominal read + write MiB | Main opportunity |
| --- | ---: | ---: | ---: | --- |
| reshape | 73 | 86.56 | 173.12 | Use a metadata view when storage order, aliasing, and lifetime permit. |
| affine gather | 33 | 42.76 | 85.51 | Alias identities; represent fixed slices by offset/strides; fold broadcasts into consumer loads. |
| transpose | 15 | 98.86 | 197.71 | Compose nine weight transposes with FP8 packing; propagate or retile six activation transposes. |
| concat | 5 | 2.48 | 4.95 | Write pieces into their final destination, including the KV cache, where the buffer contract permits. |

The sum is **461.3 MiB of nominal source reads plus output writes** for these 126 C regions in one expert-layer request. This is a static count of bytes described by the generated copies, **not measured host DRAM traffic or latency**; cache hits and a revised memory plan change the actual cost. The 121 reshape/gather/transpose regions alone account for about 456.3 MiB.

The original nine weight transposes took argument-fed F32 projection weights, produced 90 MiB of transposed outputs, and fed one MXU0 contraction each. Every following precision plan set `target_axes_from_source=[1,0]` for the RHS, restoring Atlas's `N×K` packed orientation. The new pass composes that source transpose into the matmul RHS map and the precision conversion reads the original weight. The 21 removed gathers used identity index maps, equal input/output types, and no attributes. The six remaining transposes and 12 remaining host gathers need separate placement or layout proofs.

Atlas VPU operates on BF16 tiles and provides elementwise arithmetic and tile move; it does not provide a general F32 gather or tensor transpose instruction. Atlas XLU can transpose a **32×32 FP8 tile**, which may help after quantization for an activation transpose. Larger tensor permutations also need tile addressing and movement. The first choice is to remove views and compose layouts into producers, consumers, and the FP8 packer; remaining real movement can be assigned to DMA, XLU, or VPU according to format and cost. A region count alone does not measure the host penalty. A connected host/device run should bracket host cycles and actual transferred bytes before claiming a speedup.

## Shapes requested and shapes measured

`shape_demand.csv` has 42 GEMM family/phase rows representing **29 distinct M×N×K source geometries**, seven distinct attention geometries, and one π₀.₅ patch-convolution geometry. Compilation generated **74 diagnostic shape cases**: 33 GEMM, 28 attention-score, and 13 flattened patch-matrix. Compilation is not a latency measurement.

The retained one-axis measurements comprise **30 distinct cases**: eight π₀.₅ expert-gate GEMM shapes, 18 QK score shapes across Gemma decode / π expert / π vision, and four π patch matrix shapes. The gate and patch measurements use synthetic admitted E4M3 inputs; their program cycles are useful for tile-boundary studies but are not source-model accuracy or complete layer latency. Additional real-value π expert projections have been measured individually. Across the 29 distinct GEMM source geometries, only **six** have a full-geometry timing receipt, including the synthetic Gemma decode gate and five distinct real π expert projection geometries. Three of seven attention source geometries have score-only anchor timings; no complete attention operation is timed. The patch timing covers its flattened matrix multiplication, not extraction and bias for the full convolution.

Equal cycle counts in the sweep follow equal physical work:

| Program and shape change | Physical effect | Warm modeled cycles |
| --- | --- | ---: |
| π gate GEMM, M=50→63→64 at N=4096, K=1024 | Two M tiles and 26 launches throughout | 15,076,880 throughout |
| π gate GEMM, M=64→65 | Third M tile; panel plan changes to 32 launches | 15,076,880→22,267,744 |
| π gate GEMM, K=1023→1024→1025 | 32→32→33 K tiles | 15,076,880→15,076,880→15,536,144 |
| Gemma decode QK, M=1→31→32→33 | One→one→one→two M tiles | 78,035→78,035→78,035→156,067 |
| π vision QK, K=71→72→73 | Same padded K tile count and program schedule | 433,311 throughout |

The [30-case figure generator](plot_atlas_evidence.py) plots every measured one-axis case and annotates absolute model cycles. Cases on the same line are independent program runs with one source dimension varied; color distinguishes M, N, and K. Flat segments do **not** imply equal useful throughput, because useful FLOPs change while padded tiles and transfers may stay constant.

## Definitions and correct utilization denominators

Every reported fraction uses the **same device-cycle interval** for its numerator and denominator. These intervals omit host C, QEMU/Spike, and application-wide stalls outside the measured program. A source-equivalent layer would require one connected execution trace, then per-unit counter deltas across the complete layer interval.

| Quantity | Definition | Interpretation |
| --- | --- | --- |
| MXU0 busy fraction | Δ`MatrixExecutionUnitSystolic.busy_cycles` / Δ`Core.cycle_count` | Modeled time with MXU0 work in flight. |
| MXU1 busy fraction | Δ`MatrixExecutionUnitInner.busy_cycles` / Δ`Core.cycle_count` | Modeled time with MXU1 work in flight. |
| VPU busy fraction | Δ`VectorExecutionUnit.busy_cycles` / Δ`Core.cycle_count` | Modeled time with VPU work in flight; not a FLOP-rate efficiency. |
| Other unit busy fractions | Matching XLU, DMA, LSU, Scalar counters / the same cycles | Components can overlap, so fractions need not sum to 100%. |
| Useful MXU fraction of peak | `2×M×N×K / (device cycles × 2048 FP8 FLOP/cycle)` for the **selected** MXU and a complete GEMM | Algorithmic useful work, including tail inefficiency. MXU0 and MXU1 each have a 32×32×32 command every 32 cycles at the port limit (1024 MAC or 2048 FLOP/cycle); their different pipelines and schedules still matter. |
| DRAM effective bandwidth / calibrated peak | `(DMA load bytes + DMA store bytes) / device cycles / 1.476999 bytes per model cycle` | Average transferred bytes relative to the pinned curve's highest measured bandwidth, **not DRAM busy cycles**. |

The pinned memory curve `ee290sim_vcs_probe.json` has SHA-256 `282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`. Its 32-byte beat, one-channel, 0.5 GHz VCS/DRAMSim2 probe reaches **738.499536894103 MB/s** at its highest measured point, or **1.476999073788206 bytes per model cycle**. The existing profiler's `DRAM` *resource charge* is `ceil((load_beats + store_beats − 1) / 0.046156221055881436)` per serialized launch. It is an optimistic minimum service time at that bandwidth; it is **not measured DRAM occupancy**. For the real Q projection, 270,336 transferred beats give a 5,856,957-cycle charge versus 7,421,518 measured device cycles, or 78.9%. We use the same measured bytes and duration to report average effective bandwidth / calibrated peak instead of calling the charge “utilization.”

The new counters were taken directly from the pinned `npu_model` Core execution units with `numerics="rtl"` and the calibrated curve backend. The patch probe measures the **same real 32×32 output tile and identical E4M3 input bytes** with the compiled MXU0 program and a separate hand-scheduled MXU1 program. The different program schedules and numerical outputs mean their cycle counts are not a controlled MXU0-vs-MXU1 speedup claim.

| Measured device program | Cycles | MXU0 busy | MXU1 busy | VPU busy | DMA busy | DRAM effective BW / peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| π expert Q projection, 50×2048×1024, compiled MXU0 | 7,421,518 | 8.9% | 0% | 0% | 86.7% | 78.9% |
| π patch matrix tile, 32×32×588, compiled MXU0 | 35,063 | 8.7% | 0% | 0% | 86.8% | 79.1% |
| π patch matrix tile, 32×32×588, hand-scheduled MXU1 | 35,018 | 0% | 3.8% | 0% | 88.3% | 79.2% |
| π expert masked softmax, 400×1018, VPU | 7,073,477 | 0% | 0% | 2.7% | 93.5% | 87.4% |

The table reports every unit in the generated [unit-occupancy figure](plot_atlas_evidence.py), including zero entries for XLU and the measured LSU and Scalar fractions. The earlier presentation chart used instruction service-charge bounds for MXU/VPU, which are smaller than or different from busy cycles; it should not be labeled utilization. There are no honest per-layer unit-occupancy values yet because **no full source-equivalent layer execution** is retained. The generated 122-row layer inventory leaves those timings empty rather than estimating them from individual programs.

## Reproduce the figures and checks

Run from this Merlin worktree with the retained task `.tmp` and presentation package. These commands write fresh output paths under the task's `.tmp`:

```sh
python3 examples/atlas/whole-model/audit_generated_lowering.py \
  --application ../.tmp/pi05-global311-application-v4 \
  --out ../.tmp/pi05-global311-lowering-audit-recheck.csv
python3 examples/atlas/whole-model/audit_host_layout_regions.py \
  --application ../.tmp/pi05-global311-application-v4 \
  --out ../.tmp/pi05-global311-host-layout-audit-recheck.csv
../.tmp/venv/bin/python examples/atlas/whole-model/plot_pi05_region_flow.py \
  --audit ../.tmp/pi05-global311-lowering-audit-recheck.csv \
  --out ../.tmp/atlas-region-flow-recheck
../.tmp/venv/bin/python examples/atlas/whole-model/plot_atlas_evidence.py \
  --package out/artifacts/presentation/atlas/v1/presentation_atlas_v1_20261106T172928Z_4d9453d \
  --patch-probe ../.tmp/pi05-patch-mxu-comparison-busy-v1/probe.json \
  --softmax-receipt ../.tmp/pi05-expert-real-softmax-busy-v1.json \
  --q-receipt ../.tmp/pi05-expert-q-real-profile-busy-v1.json \
  --memory-curve ../.tmp/npu_model_source/npu_model/configs/memory_curves/ee290sim_vcs_probe.json \
  --out ../.tmp/atlas-evidence-plots-recheck
```

The figures are **PDF vectors** with PNG slide copies. The receipt scripts [complete projection](profile_complete_projection.py), [patch MXU1 probe](probe_patch_mxu1_continuation.py), and [real softmax](profile_pi05_real_softmax.py) now record every modeled execution unit's busy-cycle delta. The reruns retain the original program hashes, output hashes, and device cycles, so the extra counters did not change measured program behavior.
