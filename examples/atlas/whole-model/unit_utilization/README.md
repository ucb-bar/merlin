# Atlas source-value unit utilization, 2026-11-11

These diagnostics use Merlin `--atlas-bringup-no-dram` and the registered
Atlas-MLIR pipeline with `precise-resident-slots=true`,
`prefetch-resident-weights=true`, and `profile-kernel-cycles=true`. The one
user flag activates the bringup memory mode. Semantic requests and pinned
source tensor values are recorded beside the emitted virtual IR; the virtual
source still lists tiles/panels in a generator-chosen order. Atlas-MLIR owns
virtual scheduling, register allocation, spilling, and machine lowering.
This is not yet proof that the compiler found a globally optimal phase plan.

## Measured npu_model diagnostics

All rows use the same DBG1/C00 in-program ROI. Each isolated image exactly
matches its independent numeric oracle and checks the full 1 MiB VMEM with
seeds 317 and 719. Sparse-host qualification additionally uses distinct
nonzero omitted-byte backgrounds `0x5A` and `0xA7`; only the declared source
window must be staged on FireSim. Every program is at most 64 KiB IMEM and
contains zero DMA instructions. No physical board result is claimed here.

| Source-value diagnostic | DBG1 cycles | C01 instret | Unit busy / DBG1 | Source-valid work | Padded issued work | Productive / structural nominal peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate K720 raw MXU0 | 1,825 | 246 | 1,682 / 92.16% | 737,280 MAC | 753,664 MAC | 39.45% |
| Same captured FP8, MXU1 IP tree | 2,506 | 269 | 1,571 / 62.69% | 737,280 MAC | 753,664 MAC | 28.73% |
| Gate activation K720 BF16 ×0.5 VPU ablation | 4,720 | 417 | 1,583 / 33.54% | 23,040 mul lanes | 23,552 mul lanes | 30.51% |
| Expert layer0 M0×N2048 SiLU(gate)×up VPU | 30,045 | 2,099 | 21,248 / 70.72% | 327,680 lanes | 327,680 lanes | **68.16%** |

`productive = source_valid_work / (structural_issue_capacity × DBG1_cycles)`.
The K720 tail has sixteen padded K positions in its final 32-wide panel;
the emitters verify those source bytes are zero. MXU0/MXU1 structural issue
capacity is 1,024 FP8 scalar products per cycle. VPU elementwise capacity is
16 BF16 lanes per cycle, applied separately to three multiply, one add, and
one tanh operation for each SiLU output. These are nominal structural
denominators, **not calibrated sustained peaks**. Broad npu_model unit busy
is a separate duty measure; FireSim's passive RTL `computeBusy` histogram is
still pending.

The MXU0/MXU1 gate input bytes are the exact captured pretrained FP8 values.
They include FP8 subnormals but no NaNs or values outside the finite E4M3
domain. MXU1's anchored accumulation tree flushes subnormal products and
rounds differently from MXU0's ordered systolic FMA; their independent oracle
outputs differ and are checked separately. The simple VPU half-scale uses
source activation values but is an isolated operation ablation, not a
SmolVLA layer output.

The SiLU isolate uses the pinned first-flow TorchAO-chain expert layer0
gate/up intermediate FP32 arrays, rounded to BF16 at the diagnostic ABI. Its
natural on-Atlas operator is `gate_half = gate × 0.5`, `tanh(gate_half)`,
`one + tanh`, `gate_half × sum`, then `× up`. The oracle implements BF16
multiply round-to-nearest-even and BF16 add truncation without npu_model
arithmetic, using the SHA-pinned exhaustive RTL tanh lookup table. Source
FP32-to-BF16 conversion was independently compared with Torch on all 65,536
gate and 65,536 up input values with zero bit mismatches. Staging these two
intermediates is for isolation only; the connected full-layer path retains
intermediates on Atlas.

## Combined source gate baseline

The first-flow pretrained gate M50×N128×K720 experiment has eight distinct
M/N output tiles with prepacked source FP8 activation and natural BF16 output
scale on VPU. It compiled to 15,284 bytes and passed the two-seed exact output
oracle. It is an existing generator-ordered virtual program; prepacking is a
diagnostic ABI choice. This fixture was captured before the complete 302-Linear
TorchAO chain, so its values must not be mixed with the quantized-chain SiLU
fixture in a connected numerical claim. Its DBG1 window is 38,330 cycles, with MXU0 busy
20,286, VPU busy 658, and only 134 modeled simultaneous busy cycles.
Source-valid MXU0 work is 4,608,000 MAC versus 6,029,312 issued including
M/K padding, giving 11.74% productive MXU0. The VPU scale has 6,400 valid
lanes versus 8,192 issued, giving 1.04% productive VPU. The source operator
mix cannot give simultaneous 70–80% productive utilization of both units;
this result is a baseline rather than a sustained pipeline success.

The next source-derived combination should pair attention normalization,
which has more VPU work per MAC, with independent projection or gate tiles
from the same flow step. It needs one compiler-scheduled ROI with at least
10,000 DBG1 cycles and FireSim's exact eight-bin RTL occupancy. A new pass
for cross-tile MXU/VPU scheduling requires a demonstrated bottleneck and
separate review; none was added in this task.

## Connected npu_model continuations

A fresh 15-image first-32-query head-0 attention replay on the current Atlas
compiler tip checks both distinct model seeds and every full 1 MiB VMEM
state. It connects source-derived Q, all 163 K/V keys, masked softmax and PV
on Atlas, totaling 141,972 model cycles with zero DMA. Its source projections
come from the earlier per-site TorchAO capture, not the complete 302-Linear
quantized chain. The BF16 softmax probability bytes are checked by mask,
pack, zero-tail and FP32 drift, but lack a bit-exact independent oracle.
Receipt SHA256 is
`29ef2544c0b1bcde44d02837a1fae54fc28e0a36298f1b762dfbc53f4d8fe9cf`
at `../../../../../.tmp/all_v_connected_receipt.json`.

The mixed prefix/expert V3 producer was also compiled through Merlin's one
flag with the full registered pipeline and the new resident-slot and weight
prefetch options. Its binary changed from SHA256 `fe066514…` to
`59ca8aaf…`, still 11,140 bytes. Substituting that exact binary into the
connected chain passed both full-state seeds and kept the final target hash
and 16,688 V3 cycles unchanged. The substitution receipt SHA256 is
`7f580f17cf6c1ea1301a8ee9d156af8456a77fa1c6acf219df4c480edbfa138f`
at `../../../../../.tmp/attention-all-v-oneflag-v3/all_v_connected_receipt.json`.
V3's 17 prefix plus 15 expert source rows perform 1,735,680 useful MXU0
MACs versus 3,473,408 padded issued products, or 10.16% productive nominal
peak over that image. Its broad model MXU0/VPU busy duties are much higher;
neither measures simultaneous useful work.

The separate, already qualified 66-image first-flow expert MLP uses the
complete 302-Linear TorchAO-chain source fixture and one-flag compiler path.
Its first M32/N32 complete-K2048 down output is exact against the independent
ordered arithmetic oracle after every phase for both seeds. The latest
compiler-owned resident-slot/weight-prefetch result takes 206,572 summed
DBG1 cycles excluding immutable host uploads, with 96,468,992 source-useful
MXU0 MACs: 45.61% of nominal structural peak. The 66-phase partition and
resident activation prepack remain generator assisted; intra-phase slot
scheduling and next-weight prefetch are compiler owned. Its model receipt
SHA256 is `bbbaaf85c749a15eda232607e19de70fc8704e0f25f611d4a16832e175bb44c3`
at the compiler task's `.tmp/chain-mlp-prefetch-pass-model.json`. This is
one connected output tile, not a whole expert layer.

## Evidence and handoff

- Audited sparse isolate FireSim handoff:
  `../../../../../.tmp/unit-audited-firesim-manifest.json`, SHA256
  `2d21df8754ed986ca21ae25fd59c4e6880302fa71129c5d3afce7b959d0970c8`.
- Audited SiLU FireSim handoff:
  `../../../../../.tmp/vpu-silu-audited-firesim-manifest.json`, SHA256
  `fc27b0ad2210d5d79845dd6453fe3cfe794b0b045ae75d679810179e770af978`.
- High-address synthetic Atlas DMA→VPU ReLU→DMA topology probe:
  `../../../../../.tmp/dma-fased-probe-highaddr-manifest.json`, SHA256
  `a8bb0f62f5039d3d0cbbe2eb65d1aaa00f93efe0ac64289d01b12663cddcd84c`.
  It is two-seed npu_model exact at DRAM input `0x81000800` and output
  `0x81001000`, with 2,048-byte DMA load and store. Its Atlas DMA traversal
  through FireSim FASED DDR3 remains unproven; it is not a SmolVLA utilization
  result. FireSim agent has the packet and will gate DRAM performance claims
  on observed DMA→FASED traffic.

Pinned RTL submodule revision is
`0079c0541111197741a231c002e3843fa6f545b2`. Structural peak geometry
comes from `MxuParams.scala` SHA256
`586c840fda39073f580c594ad488fdf24901d22aa7dc7ebada63e2b6a503c634`,
`VpuParams.scala` SHA256
`075f0ccd51d126a8726951205a515bec00cf425e93892a2c064ccf4024606bd8`,
and MXU1's one-row-per-valid-feed sequencer SHA256
`0ded67cccb89f697b008762f6905de99f93da54bbf965dcd9a3470af11ee6193`.

## Vision encoder admission

The pinned 302-Linear full-session TorchAO capture contains first vision
encoder layer q projection weight `[768,768]` and MLP fc1 weight `[3072,768]`
as E4M3 FP8 with E8M0 scale codes `[122,117]` at both sites. The session's
seeded synthetic image and quantized weights are source-bound. A replay of
that same seed0 image through all 302 TorchAO Linear transforms captured the
actual q projection and fc1 inputs and outputs. Its full prefix KV array
exactly matches the archived quantized flow input; both FP8 weight tensors
match the captured safetensors bytes and both activation FP8 tensors match
independent packing. The compressed fixture lives at
`../../../../../.tmp/vision-layer0-quantized-source-v1/vision_layer0.npz`
(SHA256 `30770ba381cff1defa9d0ce2504790762ff897acae01bc5a8e97dcc7b764376c`);
the source receipt and replay script are committed in the managed model2MLIR
task. These are source-run values from a seeded synthetic image, not a real
camera sample, and no Atlas vision computation has been executed yet.
For M1024, even the q projection FP8 input (786,432 bytes) plus BF16 output
(1,572,864 bytes) exceeds bringup VMEM; fc1 weights alone need 2,359,296
FP8 bytes and its BF16 output 6,291,456 bytes. A 32×128×768 panel group can
fit 131,072 bytes of FP8 A/B plus BF16 output and has no K padding. Full M1024 operation latency
is in scope for npu_model and verified FireSim Atlas DMA to DDR3; no-DRAM
bringup can only run bounded correctness/isolation tiles. No generator-side
interleave or prefetch phase policy was added for this case.

The full q projection has 603,979,776 source-valid MACs and a structural
MXU lower bound of 589,824 cycles at 1,024 MAC/cycle. Its FP8 input, FP8
weight and BF16 output total at least 2,949,120 bytes of distinct tensors.
Full fc1 has 2,415,919,104 source-valid MACs, a 2,359,296-cycle structural
MXU lower bound, and 9,437,184 bytes across the same three tensor classes.
All M/N/K dimensions are multiples of 32, so these work counts contain no
tail padding. These are capacity bounds, not measured latency or DMA bytes;
the compiler's actual transfer schedule and memory traffic must be checked
when its DRAM planner is available.

A candidate balanced MXU0+VPU slice inside the source expert attention layer
could process head-0 softmax while projecting independent next-head Q tiles.
Four M32×N32×K720 Q tiles require 2,949,120 valid MXU0 MACs, with a
2,880-cycle structural minimum. The same-run head-0 mask has 4,144 unmasked
scores among the first 32 queries' 5,216 source score positions. Six
numerical elementwise or conversion operations on those unmasked scores
(scale, center, log2 scale, exp2, probability multiply and FP8 pack) account
for 24,864 source-valid lane operations; the mask decision covers all 5,216
positions, giving 30,080 source-valid elementwise and mask operations in
this proposed graph. At 16 elementwise lanes/cycle this has a 1,880-cycle
nominal bound. If all seven operations issue on all score positions, the
issued count is 36,512 lanes and its nominal bound is 2,282 cycles; the
masked numerical lanes must stay separate from productive work. Row max and
sum add at least 8,224 useful reduction operations over unmasked scores,
whose throughput needs separate VPU operation-class evidence. Thus four Q
tiles are only a starting scheduler experiment, not evidence of 70–80%
sustained overlap. The current multi-image attention chain separates
these operations. A same-run 302-site quantized source fixture now pins
expert Q [50,960], K/V [50,320], post-RoPE head0 Q/K, V, mask, scores,
probabilities and PV output; its 2.0 MiB compressed file SHA256 is
`ebc95e1db5fd7763f63a18ac897f87833ede1493d6093b5d1206a33eb859274d`
in the managed model2MLIR `full_session_seed0` fixture directory. The
head1/head2 Q columns and head0 attention reference values therefore share
one quantized first-flow run. This is source FP32 attention arithmetic; Atlas
BF16 softmax still needs an independent numerical oracle.

A compiler-owned proof would normalize the captured TorchAO FP8 cast/dequant
sequence into Atlas quantization operations, then admit the source DAG for
head0 Q/K/V→RoPE→QK→masked softmax→PV and independent head1/head2 Q
projections. The compiler would choose tile banking and legal order from DAG
dependencies, preserving all numerical intermediates on Atlas. The first
bounded model gate would require bit-exact Q/K/V, mask, probability and PV
checks against an independent Atlas BF16 arithmetic oracle under two
distinct initial VMEM seeds, plus bounded drift from the source FP32
reference. A sustained ROI would include multiple
head/query blocks and at least 10,000 DBG1 cycles, with source-valid versus
padded issued MAC/lane work, C01, and eight passive FireSim RTL occupancy
bins. The DRAM variant would require nonzero, verified Atlas DMA traffic
through FASED DDR3. No such schedule or utilization result is claimed yet;
full-stage native compilation currently stops at the unannotated TorchAO
F32→FP8 cast and needs compiler source normalization first.
