# SmolVLA Atlas offline continuation after the premature checkpoint

The 2026-11-10 finite test matrix was marked complete after 38 minutes. That
was premature for the requested full-layer preparation. The board is still
disconnected; all work here is offline. The [earlier matrix](OFFLINE_RESULTS_MATRIX.md)
remains useful evidence for individual primitives, but none of its repeated
gate, 32-key attention, or K32/K64 patch results is a complete SmolVLA layer.

## Acceptance for the remaining work

| Layer path | Executable proof required | Current smallest gap |
| --- | --- | --- |
| Expert gate | One source-derived M32×N32×K720 output tile with 23 distinct K32 panels (last panel padded), on-device BF16→E4M3 packing, correct MXU accumulation, one final scale, and exact target arithmetic; then all M50×N2048 tiles using VMEM weight banks | All 50×2048 outputs now run exactly across three phases in a hand-scheduled reference; Merlin→Atlas virtual `--atlas-compile` with VMEM boundaries and physical bank transport remain open |
| Expert attention | Source-derived 64-wide, 163-key masked QK→softmax→PV with connected device-resident Q/K/V producers or device-resident outputs from projections; exact target outputs and matched-policy FP32 error | Full source head is captured and a 32-query/163-key hand reference executes with Q packed on device; remaining query rows, K/V producers and virtual compiler path remain open |
| Vision patch Conv2d | One complete source-derived K768 output tile with on-device strip gather, 24 K32 updates, final source-consistent bias policy, and exact result; then strip/output streaming for M1024×N768 | Complete K768 tile is exact; pipelined scalar gather takes 68,082 cycles, and full 768-tile streaming remains open |
| TorchAO compiler bridge | Strictly recognize Atlas E8M0 pack and contraction in the captured graph, preserve selected codes and target arithmetic, and keep numerical intermediates on Atlas | One pinned gate32 site has a selected-BF16 template-backed VMEM result; a true Merlin virtual emitter and one-flag Atlas resident mode are in progress |
| Utilization | Report complete-interval MXU0/MXU1/VPU engine duty **and** useful MACs/cycle against nominal peak; optimize source-derived tile schedules, with 70–80% as the user’s target where architecture and dataflow permit | Full hand-reference gate yields 327.28 valid MAC/cycle, MXU0/MXU1/VPU busy 56.15/34.59/25.40%; actual compiler-generated utilization remains unmeasured |

An executable proof needs a source/fixture/quantization policy tied to the
pinned pretrained checkpoint; an emitted, independently decoded image under
64 KiB IMEM and 1 MiB VMEM; zero DRAM/DMA; two exact pinned `npu_model`
replays with all outputs, required intermediates, untouched VMEM and guards;
cycle/instret and unit activity; and an explicit source-versus-target error
measurement. A capacity estimate or a repeated same-panel run does not pass
this gate. Full-layer claims additionally require the connected dataflow,
tail handling, and every tile or a reproducible streaming schedule.

The [three-phase N896 gate VMEM plan](evidence/smolvla-gate-vmem-bank896-plan-v1.json)
fits a full BF16 input/output, one FP8 weight bank, reserved constants, and
32 KiB scratch with 65,532 bytes headroom. It is a capacity result only.
The remaining immutable-weight transport must never read back numerical
intermediates to the host. Model2MLIR's current TorchAO `AtlasE8M0Linear`
captures a format transformation followed by F32 linear arithmetic, so
selecting Atlas BF16/MXU arithmetic requires an explicit target policy and
measured numerical drift; a silent rewrite would be incorrect.

The [expert MLP capacity plan](EXPERT_MLP_VMEM_CAPACITY.md) additionally
checks pretrained gate/up/down weights and padded M64 layouts. Interleaved
gate/up phases of 704/704/640 columns and down phases of 256/256/208 fit
inside 1 MiB, with 59,388 and 143,356 bytes of headroom respectively. This
does not establish on-device SiLU, the full projection schedules, or bank
transport. The one-site [TorchAO selected-precision bridge](TORCHAO_GATE32_SELECTED_VMEM.md)
is exact against its Atlas BF16 oracle in two pinned model runs, but its
captured F32 reference differs in 998 of 1,024 outputs. The choice of target
arithmetic is explicit and its scope remains one hand-scheduled tile.

All physical board actions remain stopped. Once a connected board is again
available, run only reviewed, reversible candidates in increasing VMEM and
execution complexity, and stop at the first identity, output, counter,
restoration, or liveness failure. The new offline work does not authorize a
board run.
