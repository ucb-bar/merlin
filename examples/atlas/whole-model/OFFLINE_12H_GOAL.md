# Offline Atlas qualification goal: 2026-11-10 evening to 2026-11-11 07:08 PST

This was a finite primitive-qualification checkpoint, not completion of the
user's requested full-layer preparation. It was marked complete prematurely;
the [full-layer continuation](FULL_LAYER_OFFLINE_CONTINUATION.md) records the
remaining executable acceptance gates. The board remains disconnected.

## Operating boundary

The SoC board is idle for this interval. Do not open JTAG or USB, run OpenOCD,
reset, flash, or execute any image on physical hardware. Prepare scripts and
artifacts only. Stop at 07:08 PST even if an optional diagnostic remains open;
record its exact blocker and next step. Stop earlier when the finite matrix
below and its evidence are complete. Do not run open-ended shape, delay, or
quantization searches.

Work in managed task `smolvla-atlas-layers`. Commit each coherent result on
the task branches; do not push or merge to main. Place generated files and
logs in the task `.tmp/`. Keep all board-ready candidates at VMEM offset
`0x1000` or higher, within a conservative 1 MiB VMEM budget and 64 KiB IMEM
budget. Treat DRAM as unavailable in **every generated executable candidate**,
including host-ISS diagnostics; require zero DMA bytes. A shape that needs
DRAM without an implemented VMEM-only banking or streaming schedule is a
bounded refusal, not a runnable candidate. Verify selected
Atlas RTL and tool hashes, pinned TorchAO fixture hashes, and pinned
`npu_model` source revision `74982e7c68bd28ba6505b4df37290f198102ccce`.

## Fixed test matrix

| Family | Offline completion condition | Current evidence |
| --- | --- | --- |
| Gate32, MXU0 and MXU1 | BF16 activation packed on VPU, immutable pretrained TorchAO weight, independent unit-specific BF16 oracle, VPU scale, zero DMA, two exact model runs | Both model and guarded SoC board pass |
| Gate32 reuse, 2/4/8 panels | Serial and interleaved schedules for each size on MXU0 and MXU1; exact outputs, protected VMEM, busy fractions and overlap | MXU0 and MXU1 model sweeps pass; board not requested during this interval |
| High-utilization runtime-pack sweep | Prioritize one MXU and VPU together: BF16 activation pack→MXU→VPU scale on every tile, zero DMA; test only 8/16/32 panels, then 64 only if 32 is close to 70% and within both memory limits. Stop when both MXU and VPU reach at least 70% busy over the same complete interval, or record the measured bottleneck after this finite set. | Met in pinned model at 32 panels: 70.05% MXU0, 89.90% VPU, 4,771 complete cycles; exact ×2, zero DMA. No 64-panel sweep needed. |
| Mixed MXU0+MXU1 | At most one fixed same-panel mixed-unit probe with independent oracles and measured simultaneous busy cycles | Qualified in pinned model, guarded runner prepared |
| Attention32 | Synthetic and pretrained 32-key QK→VPU softmax/FP8 pack→PV in one no-DMA image; two model runs, input/intermediate/output checks and independent 32-key FP32 error bounds; board candidate shifted above `0x1000` and requalified | Shifted pretrained image exact in pinned model; guarded runner prepared and offline recovery tested |
| Vision patch32 | One source-derived K32 Conv2d partial panel, VPU activation pack, MXU0 and VPU scale, exact output; one bounded feasibility probe for device strip gather and complete K768+bias scheduling | Partial tile model and board pass; device K32 gather and K64 accumulation exact in model, full K768+bias remains a bounded refusal pending counted loop and streaming |
| Full-shape admission | Full gate and expert QK/PV dimensions compiled or explicitly refused with IMEM, VMEM, tile/weight banking, and DMA requirements | Initial shape receipts exist; reconcile into final matrix |

The gate reuse cases deliberately repeat one captured panel to isolate
scheduling. They are not eight distinct model tiles. The attention Q/K/V
fixture bytes are prepacked test inputs; a connected layer must pack those
activations on Atlas or consume device-resident FP8 from projections. The
patch fixture gathers a two-row image strip on the host **only to construct a
test input**. Device gather, the other 23 reduction panels, accumulation,
post-reduction bias, and output streaming are separate requirements. Do not
label either partial diagnostic a full layer.

For the high-utilization sweep, keep one pretrained weight tile immutable and
pack BF16 activations on Atlas for each repeated panel. Use the known-safe
schedule as the baseline and at most one shortened-wait candidate per panel
count. Report MXU and VPU busy fractions against the **same full program
interval**, including setup and stores, with exact two-run output checks.
An isolated peak window is additional data, never the primary utilization
denominator. Here `busy_cycles` means an engine has an in-flight operation;
MXU pushes and pops count alongside matmul, so also report actual matmul
commands and useful work. These model fractions are not board-side per-unit
measurements. The target is at least 70% for one MXU **and** the VPU. If the
bounded set cannot reach it, report the best measured pair and the limiting
unit or dependency; do not extend the search without a new explicit plan.

## Pass gates for every executable candidate

1. Verify source, fixture, model revision, selected RTL, emitted image, and
   input/output hashes. Admit only finite-normal Atlas E4M3 bytes under the
   selected unit policy, with the recorded E8M0 codes and exponent restoration.
2. Compile and independently decode the exact image. Require **zero DMA**,
   a terminal ECALL, IMEM at most 64 KiB, and protected VMEM plus guards
   at most 1 MiB. Reject address overlap and VMEM below `0x1000` for a
   physical-board candidate.
3. Run the pinned `npu_model` twice with RTL numerics, randomized initial
   state, a finite cycle bound, and a drained completion check. Compare every
   output byte and required intermediate with an independent unit-specific
   oracle or an explicit FP32 error bound. Check unchanged inputs, all touched
   VMEM, and guards. Require repeatable cycles, cycle CSR, instret CSR,
   MXU0/MXU1/VPU/DMA busy cycles, and reported overlap on the same complete
   device interval.
4. For attention, compare against the **same 32-key unmasked policy** as the
   test image. Record probability row sums, probability error, and PV error.
   Do not compare a 32-key tile to the pretrained 163-key masked softmax as
   if they were source-equivalent.
5. For patch or full-shape feasibility, check the real shape and memory
   traffic, and record a refusal if gather, banking, reduction, bias, or
   source arithmetic cannot be admitted. A refusal is a completed bounded
   diagnostic when it includes the exact failed gate and smallest next fix.

## Host ISA and next-day board preparation

Use the existing QEMU→`npu_model` bridge if its host ELF and MMIO delegate
support the VMEM/IMEM/CSR contract of one admitted image **without DRAM**. Run **one** minimal
QEMU host dispatch with exact input and output bytes and a receipt that
separates host ISA execution from `npu_model` cycles. If the bridge or QEMU
binary is absent or only supports DRAM-backed programs, make **one** minimal
checked probe and record the missing path or precise incompatible operation.
Do not substitute the bridge's DRAM path. Plain Spike or QEMU CPU execution
cannot stand in for Atlas device execution;
Spike is useful only with an equivalent Atlas MMIO delegate. Do not install
or build a new emulator stack without a specific, bounded need.

Prepare, syntax-check, and hash bounded OpenOCD runners for the shifted
pretrained attention tile, the MXU0 and MXU1 eight-panel interleaved streams,
and the one mixed-unit tile if it passes model admission. The 2/4-panel and
serial variants are offline ablations, so they need no separate board runner.
The gate single-panel and patch partial runners are already qualified on the
board. Each new runner must check target identity, stop
Atlas, save its complete touched VMEM window and guards, stage and read back
all operands and IMEM words, start exactly once, poll finitely for ECALL,
compare every expected output/intermediate and cycle/instret bracket, stop
Atlas on both pass and failure, restore and read back every saved VMEM word,
and resume the host only after a confirmed stop and complete restoration.
If stop or restoration fails, leave the host halted and report the recovery
state explicitly. Mark `board_ready=true` only after all offline checks.
Do not execute these runners during this goal.

## Deliverables and stopping rule

Maintain one concise results matrix with one row per fixed case: source
shape, panel/reduction coverage, TorchAO E8M0 codes, image/VMEM sizes,
host-staged versus device-resident values, exact model result or measured
error, cycles/instret, unit busy fractions, overlap, DMA, host-ISS status,
board status, and artifact/receipt links. Distinguish existing board results
from new model-only evidence. Add a next-day run order that begins with one
small identity/counter check, then the admitted candidates in ascending
memory and execution complexity. Note the physical board's last known
restoration and host-resume status without touching it.

Finish when every fixed row has either all applicable pass gates and a
prepared runner, or one reproducible refusal with an exact next action;
the QEMU branch has one pass or one checked incompatibility; the matrix and
run order are committed; the finite high-utilization sweep has met 70%/70%
or documented its best exact result and limiting dependency; and all
worktrees are clean. The 07:08 PST cutoff
also ends the effort: report completed rows and concrete blockers, then stop.
