# SmolVLA on Atlas — optimization ledger (for slides)

One row per compiler optimization / platform change. Numbers are measured unless marked "est.".
Backends: npu_model (RTL numerics, uncalibrated DRAM), FireSim U250 (tethered = legacy
SerialTL image; EE290Sim = direct AXI4 -> FASED DDR3, primary since 2026-11-12), board (Sophia
Lake, no DRAM, JTAG). Useful MXU = valid MACs / (1024 x cycles).

## Kernel-level (vision q_proj, source FP8 1024x768x768, exact vs dense oracle e64b0662)

| Step | Pass / commit | npu_model cycles | useful | FireSim tethered cycles | useful |
|---|---|---|---|---|---|
| Ordered baseline | — | 32,752,450 | 1.80% | 83,896,293 | 0.70% |
| MXU1 A-resident | Atlas-MLIR 583a0d1 | 19,167,997 | 3.08% | 48,902,022 | 1.21% |
| Exponent hoist | 89cd2e2 | 16,616,930 | 3.55% | 42,500,456 | 1.39% |
| blocked-a-vmem 16 rows | c68ac2e/589dedb/99b44cb | 4,310,369 | 13.7% | 8,541,285 | 6.91% |
| + factor hoist + inline stores | 96fc33c, de9a495 | 3,081,561 | 19.1% | 6.94M | 8.5% |
| 8-row inline -> weight-stream-v1 (opt-in) | 770d2c0 | 3,915,651 -> 3,497,111 (-10.7%) | 15.1% -> 16.9% | packet 10 pending | |

Batched QK 15x50x163x64: 1,630,209 -> 1,034,849 -> 501,708; PV 15x50x64x163: 947,049 -> 750,809 -> 399,063
(a36633e exponent hoist, 14bcda2 batched blocked). Gate 50x2048x720 MXU1: resident 2,618,854 -> blocked 1,491,881
-> hoist 1,415,778 -> inline 1,373,142.

Reference: upstream atlas-npu hand-written npu_model kernels (configs/programs, 79 programs): 0.97-1.58% useful MXU,
DMA busy 74-95% (tiny one-tile demos). Root `.tmp/upstream-kernels/results.json`.

weight-stream-v1 other shapes (npu_model, exact): gate 1,373,142 -> 1,367,446; o_proj 847,923 -> 833,021; down 1,315,512 -> 1,290,021; vision DMA busy 87.2% -> 97.2%, 1.350 B/cycle sustained.

## Fusion / graph passes (npu_model device cycles, bit-exact two seeds)

| Route | Commit | Example | Before | After |
|---|---|---|---|---|
| f32->bf16 fold (pointwise producers) | 5ac40fe (+ Merlin fold 520868409) | removes ~276/553 conversion launches per flow step | — | est. |
| pointwise_quantize_chain | c0c0b12 | 50x720 mul -> 3 quantizers | 1,735,997 | 255,027 |
| pointwise_quantize_chain | c0c0b12 | 50x720 mul -> 1 quantizer | 722,739 | 185,659 |
| pointwise_vmem_chain | fb3fbba | RMSNorm tail -> 3 quantizers (5 launches -> 1) | 1,952,107 | 326,536 |
| pointwise_vmem_chain | fb3fbba | RoPE | 338,328 | 201,905 |
| both chain routes | — | per flow step | 1284 regions | 1071 regions; est. -50M cycles, -210 launches |
| value numbering (CSE) | Merlin a83e449a4, Atlas e4705df | per flow step | 180 quantizer regions | 148 (dry plan) |
| byte-range views | Merlin 85e25debc, Atlas 217ae8a | per flow step | 731 layout regions | 546 become views (dry plan) |
| fp8-weights-at-bind | Merlin 971650a9d, Atlas 73beece/461d71d/83b18b9 | per flow step | — | est. -102 MB H->D |
| embedding_device | Atlas 99931ae, 85ed7cb | prefix token lookup | host region | 1 launch, 4,894 instr, table bound once |
| select-keep masked softmax | Atlas 0aded2d, 91d4be0 | unblocked flow step 0 | host/blocked | device |
| layout propagation / mask folding | compiler task | flow host regions | 51 | 0 (v11) |

## Whole flow step 0 (npu_model)

| Build | Launches | Instructions | H->D | modeled kernel cycles |
|---|---|---|---|---|
| v7 (first exact flow step) | 3,466 | 591.9M | 748 MB | 1,888,435,306 |
| v11 (0 host regions) | 12,106 | 465.7M | 474 MB | — |
| v13 (counted QK + blocked MXU1) | 7,370 | 221.7M | 468 MB | 756,217,867 (2.50x vs v7) |

v13 per kind (v7 -> v13): exact_float 650.9M -> 244.6M; layout 659.1M -> 201.7M; already_quantized 391.4M -> 122.8M;
activation_quantize 89.3M, pointwise 58.2M, masked softmax 28.8M, pointwise_math 7.7M, reduction 2.9M (unchanged).

## Platform

| Change | Metric | Before | After |
|---|---|---|---|
| FireSim tethered -> EE290Sim direct AXI | K64 DMA B/cycle | 0.51 | 1.64 |
| same | K64 kernel cycles | 16,036 | 5,001 (3.2x) |
| same | DMA probe pipelined / serialized | 0.534 / 0.517 | 1.86 / 1.72 B/cycle |
| FireSim tethered flow step 0 v7 | warm window | 18.18G cycles: Atlas 20.7%, host conversion 53.2%, io copies 22.4% | rerun pending |

## Board (physical Sophia Lake, all exact vs npu_model incl. cycle counters)
K720 control 3,575 cycles; head0 17 phases 151,417; gate tile baseline 20,116 vs PACK lookahead 18,948 (-5.8%);
connected MLP 65 phases 476,370 cycles. FireSim RTL connected MLP 66 phases: MXU0 useful 45.6%.

## Accuracy (flow, 10 steps, like-for-like reference)
v11 rel RMS 0.57% (step 0) -> 9.76% (step 9); FP8 source vs F32 4.08% at step 9.

## Later additions (2026-11-12 evening)
- weight-stream-v1 (Atlas 770d2c0, opt-in ATLAS_QLOOP_WEIGHT_STREAM=1): vision q_proj 8-row 3,915,651 -> 3,497,111 (-10.7%),
  useful 15.1% -> 16.9%, DMA busy 87.2% -> 97.2%, 1.350 B/cycle = 95% of model DMA peak; FireSim packet 10 queued.
- Flow v14 (= v13 + 5ac40fe fold): regions 1381 -> 1284; exact_float_device regions 148 -> 50; programs 1560 -> 1365.
- Session-invariant hoisting (Merlin 47a2ce7f0, opt-in): flow splits into preamble (192 regions, once per inference) +
  step (1060 regions, was 1252); frontier 48 buffers / 4.05 MB.
- FireSim direct-AXI DMA probe: pipelined 1.86 B/cycle (93% of spec), serialized 1.72; npu_model predicts 1.415.

Slides: "/home/agustin/work-index/11_13 Team Updates.pptx" slides 7-18 (builder:
scratchpad deck/build.py). Update both when numbers change.
- FireSim direct-AXI vision q_proj (exact, jobs 4137/4139/4141/4143): blocked16 3,729,891 (15.8% useful, DMA 0.95 B/c);
  blocked16+hoist+inline 2,637,343 (22.4% useful MXU1, MXU1 busy 23.8%, DMA 1.344 B/c = 72% of 1.86) vs tethered 6,938,672 (2.63x);
  blocked8+inline 3,299,989 (17.9%); dma-serialize costs 7.0%. Physical/model 0.84-0.87.
- weight-stream on 16-row blocked+hoist+inline (npu_model, exact 2 seeds): 3,081,561 -> 2,611,409 (-15.3%); MXU1 hidden
  under DMA 98.9%, DMA busy 96.9%; FireSim packet 11 queued. atlas-opt 104 s (exceeds 30 s native budget).
- session_inputs (Atlas 5258cff, opt-in): preamble frontier codes/exponents bound once per session.
- Concat sinking (Merlin 00777bfe9, Atlas f4a540b, opt-in): flow step 1252 -> 1060 (hoist) -> 1044 (hoist+sink) regions;
  self-attn K/V conversion 163 -> 50 rows/step; preamble 240 regions once per inference.
- opt-v2 flow step dry plan (all opt-in passes): 863 regions (130 byte views, no launch), 0 host. (v14: 1284.)
- npu_model DMA calibration vs FireSim direct AXI (upstream kernels, job 4145, all exact): matmul 1.01x; single-tile waited
  kernels 1.15-1.21x slower on RTL; overlapped attention 0.92x. VPU busy agrees within 2%; MXU busy definitions differ.
- npu_model DMA calibration (local, fixed backend: 167-cycle latency + 16 cycles/32 B beat): packet 8 2,625,513 vs FireSim
  2,637,343 (0.996), packet 6 3,178,851 vs 3,299,989 (0.963); pinned model ~0.84-0.86. Predictions: packet 10 2,600,763
  (-21% vs pkt 6), packet 11 2,119,589 (-19.6% vs pkt 8). Receipts optimization task .tmp/dbuf/cal/.
- FireSim direct-AXI weight-stream A/B (exact): packet 11 (16-row+hoist+inline+wstream) 2,164,755 cycles, 27.25% useful
  MXU1, MXU1 busy 28.9%, DMA 1.638 B/c (88%), -17.9% vs packet 8; packet 10 (8-row) 2,801,778, 21.05%, -15.1% vs packet 6.
  Calibrated-model prediction ratio 0.979 / 0.928. DMA lower bound for packet 11 bytes: 1.90M cycles.
  Vision q_proj FireSim total: ordered tethered 83.9M -> 2.16M direct (38.8x), useful 0.70% -> 27.25%.
- Compile time (Atlas 4836a71, default, byte-identical output): shared constant-fold memo per DMA address proof (was
  quadratic in addi chain depth). 16-row streamed atlas-opt 98-104 s -> ~36 s; 8-row 18.9 -> 12.3 s. Remaining: ScheduleAtlasStream
  13.8 s (timing::buildGraph), VerifyAtlasMachineStream 5.7 s, ScheduleAtlasVirtual 5.2 s.
- Byte views gate v9b (flow step 0, npu_model functional, bit-identical 844a3297): launches 3034 -> 2488 (-546); image loads
  1574 -> 1261; between-launch H->D 743.0 -> 299.3 MB (-59.7%), D->H 449.7 -> 144.8 MB (-67.8%); total 1192.7 -> 444.1 MB (-62.8%).
- Flow v14 timed profile (npu_model): 632,141,467 kernel cycles vs v13 756,217,867 (-16.4%); exact_float 244.6M -> 122.5M
  (553 -> 277 launches); 7,095 launches. Shares v14: layout 31.6%, matmul 19.4%, exact_float 19.4%, act-quant 14.1%, pointwise 9.2%.
- Gate v9 final (flow step 0, bit-identical 844a3297), between-launch host traffic: staged 1192.7 MB; views 444.1 MB;
  views + fp8-weights-at-bind 341.8 MB (-71.3%; 102.25 MB weights uploaded once at bind; 2488 launches, -546);
  views + device-resident-v1 copy boundaries: 409.3 MB but +493 launches and ~1.0e9 extra scalar admission instructions
  -> net negative, not enabled. Next: VPU admission epilogue fused into producers so they write straight to arena addresses.
- FireSim direct-AXI flow v7 step 0 (job 4153, bit-exact): 11.031G cycles (22.06 s) vs tethered 18.184G (1.65x).
  Atlas exec 1.671G (15.1%, 2.25x faster), host io copies 1.349G (12.2%, 3.0x), host conversion/packing 7.706G (69.9%, 1.25x),
  host regions 0.288G. Atlas run bank: 3,467 launches; DMA 1.037 GB in + 0.461 GB out at 0.90 B/run-cycle; MXU1 busy 7.21M,
  VPU 64.2M. By kind: exact_float 0.636G (0.19 B/c, scalar-bound), layout 0.544G (1.31 B/c), qlinear 0.325G (1.54 B/c),
  act-quant 0.087G, pointwise 0.048G, softmax 0.023G.
- Prefix v11: 2136 regions, 0 host (v9 2328 with 1 host); exact_float 263 -> 71. E2E baseline (prefix v11 -> flow v14 x10 -> decode v1) running.
- Compile time (Atlas e2bfdc8, default, identical binaries, self-check mode): timing::buildGraph resource-indexed. 16-row
  streamed atlas-compile 27.9 -> 24.1 s (load ~37): now within the 30 s budget.
- npu_model per-kind unit utilization (flow-unit-util-by-kind.txt): whole flow step 5.2 GMAC; useful MXU 0.27% (first exact
  build) -> 0.67% (+ blocked matmuls) -> 0.80% (+ fold); device DMA per step 1,498 -> 524 -> 493 MB.
- VMEM/IMEM fit analysis: weights per layer vision 7.1 / language 9.8 / expert 6.1 MB (model 353 MB) never fit; activation
  working set per layer ~9.0 / 1.6 / 0.65 MB; flow step distinct programs 146 = 173 KB (median 288 B, max 14.3 KB); prefix
  148 = 257 KB (max 21 KB). Launch+load+gaps 0.16% of FireSim flow step. Ideal DMA per flow step ~100 MB (weights + KV).
- PV on the counted route (Atlas 91f144c, default on; ATLAS_QLOOP_COUNTED_RHS_SWAP=0 restores K32): RHS final-axes swap read
  through stored strides by the host packer. PV [50,64,163]x15: 360 K32 launches -> 1; [50,64,113]x15: 240 -> 1; bit-exact
  vs K32 on 2 seeds. Removes ~3,840 launches per flow step; all 48 preamble values can stay on device.
- Correction on compile time: e2bfdc8 itself saves ~3.8 s (27.9 -> 24.1 s, interleaved, load ~37); most of the earlier
  36 s -> 28 s difference was machine load. 16-row streamed compile is within the 30 s budget under that load.
- FP8 matmul epilogue sizing (partial, v14): matmul outputs are F32 and none feed a static quantizer directly; the 16
  candidate sites are matmul -> pointwise -> quantizer, so the fusion must include the pointwise step.
- FireSim direct-AXI flow step 0, "all ops on Atlas" build (v11, job 4161, bit-exact): 10.120G cycles (first exact build
  11.031G; old image 18.184G). Atlas 1.167G (11.5%), io copies 0.723G (7.1%; 474 MB in / 168 MB out), host conversion/packing
  8.204G (81.1%), host regions 0, IMEM loads 0.014G. 12,106 launches; Atlas DMA 0.726 GB + 0.179 GB (0.78 B/run-cycle);
  MXU1 busy 7.21M, VPU 49.7M. By kind: exact_float 0.505G (0.19 B/c), qlinear 0.340G (9,716 launches, 1.51 B/c), layout
  0.156G, act-quant 0.087G. Host time around pointwise 4.05G and qlinear 3.26G (= ~6.7G of 8.2G conversion).
- FireSim direct-AXI flow step 0, views + FP8 weights at bind (job 4162, bit-exact): warm window 7.832G (first exact build
  11.031G, 1.41x; old image 18.184G, 2.32x). Atlas 1.239G (15.8%), io 0.379G (4.9%; 197 MB in / 145 MB out), host conversion
  5.910G (75.5%), host regions 0.287G, 2,488 launches. bind_parameters (outside window) 8.131G: 0.111G io + on-target SHA-256
  and FP8 validation of the 100 MB blob. Remaining host cost: pointwise wrapper f32<->bf16 conversion ~4.0G (52% of window).
- FireSim direct-AXI flow step 0, views only (job 4163, bit-exact): 9.700G (first exact build 11.031G; views + weights at bind
  7.832G). Host conversion 7.673G; already_quantized host 2.849G vs 0.978G with weights at bind. Pointwise wrapper host time
  4.05G in both = dominant remaining cost. bind_parameters on target is ~62 cycles/byte of SHA-256 (6.2G for 100 MB).
  Decomposition by optimization: memory path 18.18 -> 11.03G; byte views -> 9.70G; FP8 weights at bind -> 7.83G.
- PV counted route cycles (91f144c, pinned npu_model, region_83 [50,64,163]x15, seed 317, bit-exact vs K32): 360 launches
  -> 1; 1,593,300 -> 399,057 device cycles (4.0x). Useful MXU 7.82M MACs: 0.48% -> 1.91%.
- Softmax clamped-tail policy (Merlin 4e3c4a3ca, Atlas 6164cfc/51b5fb0; default for unmasked whole-row softmax when rowspan80
  selected): max(d,-80) before exp. Byte-identical for span<=80 rows; otherwise <2^-105 change. Unblocks SigLIP layer 1 (3 rows
  of 12,288 had span up to 83). SigLIP 12-layer FP32 scan: only layer 1 > 80; row max <= 42.7; |score| <= 46.2.

## 2026-11-13 01:40 — SigLIP layer-0 phase probe (npu_model, seed 317, operands in VMEM, all EXACT)
| Phase | Cycles | Instr | Useful |
|---|---|---|---|
| q_h00_n0 (1024x768 -> 32 cols) | 63,617 | 6,626 | MXU 38.6% (25.17M MAC) |
| attn_h00_m04 (128 q x 1024 keys x 64, QK+PV) | 114,101 | 9,677 | MXU 14.4% (16.78M MAC); softmax 1.15 scores/cycle on VPU |
| ln1_m00 (64 rows x 768) | 42,507 | 3,348 | 1.16 elements/cycle (VPU, multi-pass) |
Deck: per-unit slide now has SigLIP attention bar + phase note; flow gap table notes PV counted route 4.0x fewer cycles (399,057 vs 1,593,300).
- Deck: new slide 'FireSim RTL: Where Each Unit's Cycles Go' (q_proj cycle decomposition vs compute/DMA floors; flow-step MXU1/VPU/DMA/useful from jobs 4153/4161). Deck now 21 slides (7-27), builder build3.py on stage7.pptx.
- Memory systems clarified (2026-11-13): "old tethered image" = FireSimEE290TetheredConfig = taped-out ChipTop0 (EE290SimPeripheralConfig,
  WithNoMemPort, DRAM via 32-bit serial TL to bringup host; link simulated at 500 MHz) - 23 jobs (4050-4106). "Direct AXI" =
  FireSimEE290SimConfig (upstream EE290SimConfig, 64-bit AXI to FASED DDR3) - 17 jobs. Atlas DMA: tapeout 0.51-0.53 B/c, direct 1.86.
  Ceilings tapeout @0.53: vision 65%, language 6.0%, flow 2.7%; flow floor 185M vs 54M; whole inference ~2.3G vs 0.67G cycles.
  Physical SoC + DRAM expected <= tapeout numbers (FPGA-driven serial link slower than 500 MHz). Deck relabeled to show both.
- FireSim decode v1 (action decode, 1 region x 10 launches, no weights; runner ELF 56ebf5f2, runner script now accepts weight-free
  apps and pre-input_types manifests): job 4215 direct port bit-exact, warm window 93,054 cycles (host conversion 42.6k, Atlas wait
  20.1k, IMEM load 12.1k, io 15.0k); job 4216 tapeout SoC bit-exact, 132,010 cycles (1.42x). Decode is <0.002% of a flow step.
  Receipts: chipyard docs/atlas-firesim-u250-evidence/u250-physical-{ee290sim,tethered}-decode-v1/receipt.json.
- FireSim TAPEOUT config (tethered) vision q_proj 16-row+inline+weight-stream (job 4217, DMA/cmd counts match compiled, V status pass):
  kernel ROI 6,824,976 cycles (vs 6.94M without streaming, -1.7%), 8.64% useful MXU1, 0.519 B/cycle; npu_model 2,611,409 (2.61x optimistic).
  Note: tapeout image never exits on HTIF; results print before the +max-cycles cap (counted 5x; 32-bit max ~21.5G target cycles).
  Uncapped runs (4219, 4220) hit the wall timeout and lose the uartlog. Flow step 0 resubmitted as 4221 with cap 4294967295.
