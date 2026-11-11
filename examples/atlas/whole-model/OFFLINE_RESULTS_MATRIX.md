# Atlas SmolVLA offline readiness matrix

Updated 2026-11-10 evening. **The board is disconnected. No physical run is
authorized during the offline goal.** Every new executable candidate below
must use VMEM only, with zero DRAM and zero DMA. The practical admission caps
for the next board session are 64 KiB IMEM and 1 MiB VMEM. Model busy fractions
use each unit's busy cycles divided by the **entire device interval**; the
board has cycle and instruction counters but no per-unit busy CSR.

| Case | Source/quantization | IMEM / VMEM | Pinned model, cycles; busy fractions | Physical board | Next action |
| --- | --- | ---: | --- | --- | --- |
| [Gate32 MXU0 runtime pack](evidence/smolvla-gate32-runtime-pack-vmem-model-v1.json) | Pretrained expert gate K32; BF16 activation→VPU E4M3, E8M0 **122/116**, immutable TorchAO weight, VPU ×2^-16 | 168 B / 6,144 B | Exact ×2, zero DMA; **1,099**; MXU0 **14.65%**, VPU **17.93%** | [PASS](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md), 1,091 cycles / 33 instret, full restore | Existing qualified baseline |
| [Gate32 MXU1 runtime pack](evidence/smolvla-gate32-runtime-pack-mxu1-vmem-model-v1.json) | Same fixture; independent MXU1 cap448 BF16 oracle | 168 B / 6,144 B | Exact ×2, zero DMA; **1,099**; MXU1 **9.19%**, VPU **17.93%** | [PASS](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md), 1,091 / 33, full restore | Existing qualified baseline |
| [Two-panel interleaved MXU0](evidence/smolvla-gate32-two-panel-overlap-model-v1.json) | Same prepacked pretrained panel twice; VPU output scale, no runtime pack | 220 B / 8,192 B | Exact ×2, zero DMA; **1,401**; MXU0 **22.98%**, VPU **14.06%**, 66 overlap cycles | [PASS](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md), 1,393 / 46, full restore | Existing scheduling baseline |
| [Eight-panel MXU0 reuse](evidence/smolvla-gate32-reuse-sweep-model-v1.json) | Same prepacked pretrained panel repeated; VPU scale | 464 B / 18,432 B | Exact ×2, zero DMA; **2,233**; MXU0 **47.34%**, VPU **26.56%**, 264 overlap cycles | Not run | Prepare guarded runner; runtime-pack utilization sweep supersedes this as main optimization |
| [Eight-panel MXU1 reuse](evidence/smolvla-gate32-reuse-mxu1-sweep-model-v1.json) | Same panel; independent MXU1 oracle | 464 B / 18,432 B | Exact ×2, zero DMA; **2,233**; MXU1 **25.84%**, VPU **26.56%**, 128 overlap cycles | Not run | Prepare guarded runner |
| Runtime-pack high-utilization sweep | Repeated BF16 activation→VPU FP8 pack→MXU→VPU scale; immutable TorchAO weight | Pending, capped at 64 KiB / 1 MiB | Bounded 8/16/32 panel sweep, 64 only if justified; target **≥70% one MXU and ≥70% VPU** over the same full interval, exact ×2 and zero DMA | Not run | Optimize one safe schedule, otherwise record measured bottleneck |
| [Mixed MXU0+MXU1 gate pair](evidence/smolvla-gate32-mixed-mxu0-mxu1-model-v1.json) | Same prepacked panel sent to both units; two independent outputs | 192 B / 6,144 B | Exact ×2, zero DMA; **914**; MXU0 17.61%, MXU1 11.05%, VPU 21.55%, **35 simultaneous MXU0+MXU1 cycles** | Not run | Prepare guarded runner; one bounded mixed-unit case only |
| [Pretrained attention32 guarded](evidence/attention32-pretrained-guarded-vmem-model-v1.json) | Head-0 QK→VPU 32-key softmax/E8M0-117 P pack→MXU1 PV; Q/K 121/121, V 121; Q/K/V prepacked fixture inputs | 444 B / 7,168 B | Exact VMEM/intermediates ×2, zero DMA; **3,510**; MXU0 4.59%, MXU1 2.88%, VPU 22.68%; P max error 0.00437 and PV max error 0.000562 against matched 32-key FP32 policy | Not run; [guarded runner prepared](../../../../atlas-mlir/examples/handoff/attention32_board/README.md) and offline recovery tested | Device-resident Q/K/V producers and full 64×163 masked attention remain separate |
| [Vision patch K32 partial](evidence/smolvla-patch32-mxu0-vmem-model-v1.json) | Pretrained Conv2d filters; offline gathered BF16 test panel→VPU pack, E8M0 120/116→MXU0→VPU ×2^-18 | 168 B / 6,144 B | Exact ×2, zero DMA; **1,099**; MXU0 14.65%, VPU 17.93% | [PASS](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md), 1,091 / 33, full restore | Device gather, 24-panel K768 reduction, bias, streaming unresolved |

The attention row is a representative **unmasked 32-key tile**, not the
source model's 64-wide reduction, 163-key masked attention. Its prepacked
Q/K/V fixture does not license host numerical work between projections and
attention at runtime. The patch row is one **pre-gathered K32 partial sum**, not
full Conv2d. Repeated gate rows reuse one captured panel and are occupancy
ablations, not distinct SmolVLA layer tiles.

## Full-shape admission and no-DRAM blockers

- [Full expert gate shape](SMOLVLA_GATE_SHAPE.md): M50×N2048×K720 compiles a
  ten-launch diagnostic image against an external device window, but that
  image is **not admitted for the no-DRAM board plan**. Its FP8 weight alone
  is 1,474,560 B,
  exceeding the conservative 1 MiB VMEM cap. Its tentative 241,664 B
  per-launch I/O footprint does not solve the full-weight residency problem.
  Require a checked VMEM banking/reuse schedule; no DRAM fallback is admitted.
- [Expert attention shapes](SMOLVLA_ATTENTION_SHAPES.md): QK per head
  50×163×64 and PV 50×64×163 plus six-tile 163-column BF16 softmax compile
  separately using a diagnostic 256 KiB external device window. Those
  compiled artifacts are **not admitted for this no-DRAM board plan**. They
  are not one connected, source-equivalent masked attention image. Verify
  Q/K/V producer residency, mask, score/probability layout, key tiling, and
  numerical drift in a VMEM-only image before calling a full layer executable.
- [Vision patch shape](PATCH32.md): the BF16 image is 1,572,864 B, above the
  VMEM cap. A 3×16×512 BF16 strip is 49,152 B and flattened FP8 weights are
  589,824 B; a candidate strip/weight/output allocation is below 1 MiB
  before buffers and alignment, but gather, K768 accumulation, bias and
  streaming need a verified VMEM-only schedule.
- [QEMU host bridge](HOST_ISS_VMEM_GAP.md): one checked read-only probe found
  that the available bridge pins a different `npu_model`, exposes IMEM/CSR
  but no VMEM MMIO, and requires DRAM/DMA staging. Its checkout also lacks
  required dependencies and `qemu-system-riscv64` is absent from `PATH`.
  The VMEM-only gate cannot be admitted through this bridge as-is. We will
  not substitute a DRAM-backed run; the direct pinned `npu_model` replays
  above remain the executable device evidence.

## Next connected-board run order (for operator review tomorrow)

1. Confirm SoC USB identity and the already-qualified JTAG/host MISA and
   scalar counter smoke. Stop if the identity differs; do not probe FPGA or
   flash anything.
2. Run the smallest **new** admitted mixed-unit tile with its bounded runner,
   then the guarded attention32 tile. Require exact output, guard, cycle and
   instruction readback, complete VMEM/IMEM restoration, and host resume after
   each. Stop on any mismatch.
3. Run MXU0 and MXU1 eight-panel reuse candidates only after their offline
   runners and recovery stubs are ready. Their 18,432 B VMEM windows make
   them the longest save/restore operations. Report board cycles as latency;
   keep unit busy fractions labeled as model estimates.
4. Run a new runtime-pack high-utilization candidate only if its source,
   model, admission and bounded runner are complete. No DRAM or DMA image.

The last physical action before disconnect was the patch K32 partial tile:
`RUN_RESULT=PASS`, all 1,538 protected VMEM words restored and read back,
`HOST_RESUME_RC=0`. No board operation occurs under the current offline goal.
