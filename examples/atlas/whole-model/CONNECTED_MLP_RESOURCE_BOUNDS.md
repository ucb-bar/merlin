# Connected expert MLP: resource bounds for the pinned Atlas bringup

This note bounds **source-useful MXU0 MACs per structural nominal MAC slot** for the first flow-step expert layer-0 connected tile. It is an analysis of the current 66-image, no-DRAM compiler-generated schedule and conditional alternative schedules, not a measured sustained hardware peak or a claim that the alternatives compile. The fixture SHA256 is `d567373e2c787915b556a39f13d045c465af795579c7f76a56c047bada956a3f`; quantization ID `d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`. The two-seed full-VMEM npu_model receipt is `fixtures/quantized_chain_mlp_layer0_resident_interleaved/compiler_prefetch_model_receipt.json`, SHA256 `bbbaaf85c749a15eda232607e19de70fc8704e0f25f611d4a16832e175bb44c3` in the compiler-tuning task. It uses source FP8 weights/activations, compiler-owned precise resident slots and next-weight prefetch, and source-planned 66 phase boundaries.

## Measured schedule and denominators

The source-valid work is `2 × 32 × 2048 × 720 + 32 × 32 × 2048 = 96,468,992` MACs. Padding K720 to 23 K32 panels issues work on K736; padded products are excluded from the numerator. The RTL MXU0 PE mesh has 32×32 FP8 product/accumulate sites, giving a structural nominal 1,024 MAC/cycle, not a calibrated sustainable rate. The ideal useful-work floor is therefore 94,208 cycles. The receipt's DBG1 sum is `3,290 prepack + 64 × 3,034 producer + 9,106 down = 206,572`, or **45.6054% useful/nominal**. The integer total-cycle ceilings are 134,582 for 70% and 117,760 for 80%; they exclude between-image upload and host control time.

Each producer has 23 K panels, 69 VLOADs (one A plus two W per panel), 46 weight pushes, 46 matmuls, 2 accumulator pops, 7 VPU operations and 6 VSTOREs. Its 46 matmuls have 46×32 = 1,472 nominal valid-feed cycles. The npu_model trace records 2,498 all-op MXU0 busy cycles and **2,463 compute-only busy cycles** (`100: 2,304` plus `101: 159`) in a 3,041-cycle program window. Compute-only busy includes pipeline fill, drain and gaps; it is not a count of productive issued MAC cycles. The older `CONNECTED_MLP_RESIDENT_ACTIVATION_RESULTS.md` uses a former 2,508-cycle trace and former 5,576-cycle prepack; neither is current evidence. The current full-program compute-only sum is 163,712 = 64×2,463 + 6,080 down. The 3,290-cycle prepack has no compute-only MXU0 work.

## Current phase-decomposition upper bound

The LSU streams one 32-byte VMEM line per cycle for 32 rows. A VLOAD issued at `t` holds the compiler's VloadPath through `t+34`, with its last register write at `t+34`, so another VLOAD may start no earlier than `t+35`. The RTL's vloadBusy gate agrees with this 35-cycle legal issue interval. Thus 69 VLOADs in one producer force at least 68 consecutive start gaps, or 2,380 cycles, independently of MXU/VPU overlap. Keeping the current prepack and down costs fixed gives

`T >= 3,290 + 64×(68×35) + 9,106 = 164,716`, hence `U <= 94,208 / 164,716 = 57.194%`.

If every VLOAD's 35-cycle service interval must finish inside its measured DBG1 ROI, the stronger conditional bound is `T >= 3,290 + 64×(69×35) + 9,106 = 166,956`, or `U <= 56.427%`. The start-gap bound is the conservative one. Both apply to this exact one-hidden-tile-per-producer decomposition with current fixed prepack/down durations. They are **not** global MXU0 ceilings. Other costs and bank conflicts can only reduce attainable utilization. The former `69×32` bound is invalid for the selected timing model.

## Conditional cross-output reuse

Let `q` independent gate/up output contractions share one A VLOAD per K panel while each still needs its own W VLOAD. If all VLOAD service is paid within each group, source work unchanged, and prepack/down remain at present durations, the 128 producer contractions require 2,944 W loads plus `23×ceil(128/q)` A loads. This yields a *load-only* lower bound on total cycles and corresponding optimistic upper bound on useful MXU0 utilization:

`T(q) >= 12,396 + 35×(2,944 + 23×ceil(128/q))`; `U(q) <= 94,208/T(q)`.

| q | Groups | W bytes per group | T(q), cycles | U(q), optimistic |
| --: | --: | --: | --: | --: |
| 2 (current reuse) | 64 | 47,104 | 166,956 | 56.427% |
| 4 | 32 | 94,208 | 141,196 | 66.721% |
| 6 | 22 | 141,312 | 133,146 | 70.755% |
| 8 | 16 | 188,416 | 128,316 | 73.419% |
| 16 | 8 | 376,832 | 121,876 | 77.298% |
| 32 | 4 | 753,664 | 118,656 | 79.396% |
| 64 | 2 | 1,507,328 | 117,046 | 80.488% |

The W byte count is `q×23×1,024`. q=6 leaves just 1,436 cycles beyond this load-only floor for **all** pushes, matmul completion, VPU, stores and phase costs before missing 70%; the table therefore establishes no attainable 70% schedule. q≤32 cannot reach 80% under these assumptions, even with all non-load costs hidden. q=64's W window alone exceeds the bringup's 1 MiB usable VMEM, so that all-resident group is inadmissible. Streaming smaller DRAM-backed windows or explicitly preserving A MREG state across image reloads is a distinct unproven ABI; the q=64 residency failure does not rule those out. All 66 current images use zero DMA and no DRAM, so the table says nothing about DDR3 performance.

A legal-looking alternative to more than two live accumulators is to pin the 23 prepacked A panels in FP8 MREGs, then process gate/up output *pairs* sequentially while streaming their 46 W panels per pair. The compiler reserves 32 logical FP8 MREGs, leaving 9 for weight stages and other FP8 temporaries; there are 15 BF16 register pairs. The RTL has 32 physical MREG banks, one read and one write per bank, so aggregate register count alone does not prove conflict-free issue. The MXU0 has only two 32×32 BF16 accumulator buffers and two 32×32 FP8 weight slots. Simultaneously live q>2 accumulations require a spill/reload or this changed loop order. Holding A over multiple output pairs also needs a compiled counted image, banked weight windows, verified MREG liveness, within-1-MiB VMEM and 64-KiB IMEM, and the same source-order BF16 numerical oracle. No such schedule has been qualified.

The MXU0 feed path can accept a 32-row matmul every 32 cycles in steady state; the current 46 matmuls therefore have a 1,472-cycle *valid-feed* floor, below the 2,380-cycle VLOAD start-gap floor. The same accumulator cannot be reused until roughly 64 cycles after an issue, and a weight slot cannot be overwritten until roughly 63 cycles; alternating two slots at a 35-cycle VLOAD cadence gives at least 70 cycles between reuse. The three-entry in-flight queue permits overlap. This shows no independent steady compute-issue ceiling below the load-only bound for that simple alternating pattern. It does **not** prove that the proposed q schedules avoid MREG bank, VMEM bank, VPU, pop or dependency conflicts. The 2,463 compute-only busy cycles seen today are a trace of this schedule, not a hard feed interval.

The VPU has 16 BF16 lanes for relevant elementwise classes, but its FSM has two shared read/issue slots, and a binary op uses both. Seven VPU instructions remain per producer, with source dependency through gate/up, SiLU×up and packing. They cannot be assumed free under a q schedule. MXU1 instead uses 32 inner-product accumulation trees with different numerical order and is unused by this connected tile; the MXU0 arithmetic bound does not establish MXU1 throughput or exactness.

## Pinned RTL and compiler provenance

The read-only RTL is Atlas submodule revision `0079c0541111197741a231c002e3843fa6f545b2` under `generators/atlas-npu` in the as3 FireSim source; local read-only source paths below are relative to `/scratch/agustin/projects/chipyard-atlas/generators/atlas`. Hashes are SHA256 of the complete files.

| Source | SHA256 | Relevant constraint |
| --- | --- | --- |
| `src/main/scala/atlas/lsu/LSU.scala` | `3d67953a2696e5bdc8c6592b2585ca5b15889c3cbd30f3fc50294603d824c233` | 32-line VLOAD, busy/issue gate |
| `src/main/scala/atlas/common/VmemParams.scala` | `46c82541e1c802d5843abf2c0c924d8a9fb37660ef5f8530d0d3866a63288109` | 32-byte line and bank geometry |
| `src/main/scala/diplomatic/memory/VMEM.scala` | `69ece98e95dee38378edf225c9e51bb1b8fff2e37bf6511e7da04803459c38d2` | one RW port/bank; priority/conflict checks |
| `src/main/scala/atlas/common/MxuParams.scala` | `586c840fda39073f580c594ad488fdf24901d22aa7dc7ebada63e2b6a503c634` | 32×32, two weight slots |
| `src/main/scala/atlas/mxu/sa/PEMesh.scala` | `094b9004204d5712acc8f5e0cebe63091d084ee1950104a72c7b3a3865979282` | structural 32×32 FP8 FMA mesh |
| `src/main/scala/atlas/mxu/sa/SystolicArraySequencer.scala` | `a136889c4fd81d921cc1abc847621cb984040bac63a367c9a61de0e5babeac49` | feed/push hazards, three-entry queue, computeBusy meaning |
| `src/main/scala/atlas/mxu/WeightBuffers.scala` | `d60a53c6b5ed7cd59500c4c695d9f52a00c409c2c34dcddd298863b8192db395` | two 1,024-byte weight slots |
| `src/main/scala/atlas/mxu/AccumulationBuffers.scala` | `bb0a15ccbb44cb5d719e74f1223ca1cf98db5434df6e9df7d1354168450e202a` | two 32×32 BF16 accumulators |
| `src/main/scala/atlas/common/MregParams.scala` | `006b5190cbd5f457718d699222b1b304a6c5c78981706a6af4d3c8c123a1a93c` | 64 logical / 32 physical MREGs |
| `src/main/scala/atlas/mreg/MregFile.scala` | `4b9349ccfff146b5322180ab9e88e7a3adcc777a993beee8b863404ad3ddb79f` | bank port constraints |
| `src/main/scala/atlas/vector/VectorFSM.scala` | `8b199ab477a840067b70bf31f79022cc8f6ff0cb6235fecfd36a70c32254d598` | shared VPU issue slots |
| `src/main/scala/atlas/vector/VectorEngine.scala` | `356da155a2aa64aee5badb7496df43f80a46e21dcc017824e137cfc179f8270c` | BF16 elementwise lanes |
| `src/main/scala/atlas/common/VpuParams.scala` | `075f0ccd51d126a8726951205a515bec00cf425e93892a2c064ccf4024606bd8` | 16 lanes |

Selected Atlas-MLIR timing `lib/AtlasTiming.cpp` SHA256 `3121a01b88ee226f1df7ada145839bf7185cb25b898537e8b2ec5fcbe2f114e7` specifies `kVloadTiming={1,3,35,{0,34},{1,32}}` and MXU0 63-cycle weight-overwrite protection. `lib/AtlasVirtualAllocation.cpp` SHA256 `ce5c3a8be696c97b86fbf551721d139b84128e81dc16c1788a9f2ed41a868671` gives the FP8/BF16 register partitions. Model event definitions and exact per-phase cycle values come from the receipt above; the RTL `computeBusy` excludes push/pop but includes in-flight compute, so its duty also cannot be substituted for source-useful MAC fraction.
