# Atlas utilization ledger: npu_model and physical U250

Recorded 2026-11-11 (America/Los_Angeles). This ledger fixes the workload,
denominator, measurement window, compiler route, and evidence behind each
percentage. It is a checkpoint, not a claim of full SmolVLA execution.

The primary MXU metric is **useful MAC utilization**. The previously named
"source-useful nominal fraction" is that same metric. VPU uses per-operation
throughput and qualified lane/service utilization instead. The equations,
counting rules, peak versus realistic targets, overlap and DMA treatment
are defined in [the measurement contract](UTILIZATION_METHOD.md).

Subsequent update: the full 32-image all-MXU0 gate has now passed physical
U250 queue 4055, with DBG1 365,280, useful MAC utilization 19.71%, RTL
MXU0/VPU duties 69.47%/55.09% and overlap 37.70%. Chipyard receipt commit
`33a2a0a0` supersedes the pending full-gate status below. The distinct
45.61% connected MLP has subsequently passed all 66 phases on physical U250
queue 4059, with exact full 1MiB state after every phase, 206572 DBG1 cycles,
28779 C01 and 132 markers. RTL MXU0 computeBusy 79.19%, VPU 25.62%, overlap 7.70%;
zero Atlas DMA and host uploads outside ROI. Chipyard receipt commit 371496ef,
`docs/atlas-firesim-u250-evidence/connected-mlp-prefetch/physical-full66-receipt.json`.
These results supersede the pending connected-MLP state below. Provenance and corrected RTL bounds are in
[the connected MLP analysis](CONNECTED_MLP_ROOFLINE.md). Its previous
32-cycle VLOAD initiation assumption is superseded by the legal 35-cycle
interval. The vision A-resident 19,167,997-cycle result has also passed both
model seeds, receipt in model2MLIR commit `f54e7e8`.

Full-stage accounting update: the authenticated first-flow native application
source contains 148 reachable typed contractions: 116 qlinear, 16 QK and
16 PV. Their dense source work is 5,306,355,200 MACs (5,094,387,200 linear;
105,984,000 QK; 105,984,000 PV). Selected output-buffer bindings plus hashed
machine instructions currently attribute these to MXU1. This is a static
graph census, not measured execution or a complete action-chunk total.
`profile_application_work.py` reproduces it from the native application JSON,
checks shapes, batch broadcasting, hashes and machine unit fields, and leaves
runtime utilization null. The full 1/10/1 measurement slots remain open.

## The near-80% result

The measured **78.57%** is `npu_model` **broad MXU0 busy duty** for the
complete pretrained SmolVLA expert gate projection, M50×N2048×K720. It is
not a source-useful MAC fraction or a U250 measurement. The compiler emitted
32 N64 subgroup images across three immutable weight-bank phases. Each image
was generated from a checked Merlin semantic request, compiled through the
registered Atlas-MLIR optimized pipeline under Merlin's single
`--atlas-bringup-no-dram` flag, and replayed on one retained-VMEM model Core
per seed. The source emitter chose phase and subgroup order; the compiler
allocated, scheduled, lowered, inserted delays, and verified each image.
There were no handwritten machine instructions in the source. The two seeds
matched all 102,400 valid BF16 outputs against independent Atlas MXU0
arithmetic oracles and checked 1,046,528 VMEM bytes after every launch.
Each image is at most 5,772 bytes, fits the 64 KiB practical program budget,
and has zero Atlas DMA. Three immutable FP8 weight uploads total 1,507,328
bytes; their transport and halted IMEM-reload time are **excluded** from the
365,312 summed compute cycles. The older gate source fixture is distinct
from the later complete 302-Linear TorchAO-chain N128 diagnostic.

| Same-Core npu_model gate schedule | Summed compute cycles | Source-valid MACs/cycle | MXU0 broad busy | MXU1 broad busy | VPU broad busy | Source-valid MACs / nominal aggregate MXU peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All gate tiles on MXU0 | 365,312 | 201.82 | **78.57%** (287,040 cycles) | 13.49% (PACK relayout, no useful gate MXU1 MACs) | 55.90% | **19.71%** of one MXU |
| Half of each N64 subgroup on MXU1 | 320,960 | 229.71 | 75.23% | 31.84% | 63.63% | **11.22%** of two MXUs |

The mixed schedule is 13.8% faster in source-valid MACs per compute cycle,
but MXU0 and MXU1 use distinct arithmetic oracles and its output is not
byte-identical to the all-MXU0 schedule. Busy includes weight pushes/pops
and other unit activity. In the all-MXU0 case, MXU1 activity is a compiler
PACK relayout, not gate math. The full gate is one projection, not an expert
MLP layer, VLM, or action chunk. See the unit-task
`GATE_FULL_PHASE_COMPILER.md` (commit `aa2ec7e81`) and
`GATE_FULL_THREE_PHASE_MIXED_COMPILER.md` (commit `6196a8f3b`), with compiled
images and exact receipts under `fixtures/gate_full_three_phase_compiler/`
and `fixtures/gate_full_three_phase_mixed_compiler/`.

Other near-80/90% figures are also **activity**, not productive throughput:
the compiler-generated N64 gate has 78.33% model MXU0 busy; an isolated
runtime-pack sweep has 70.05% MXU0 and 89.90% VPU busy but only 21.5%
nominal useful MAC throughput; the connected attention V3 has 84.4% MXU0
and 89.7% VPU broad busy but only 10.16% source-useful MXU0. The older
`OFFLINE_RESULTS_MATRIX.md` and `unit_utilization/README.md` in the unit
task identify those distinct workloads. A previously quoted 76.8% from a
static compute-floor/instruction-bound comparison was hypothetical, not a
measured run; it must not be plotted as an achieved result.

## Denominators and counter semantics

For a target interval of `T` DBG1 cycles, report these as separate columns:

* `MXU source-useful fraction = source-valid scalar MACs / (1024 × T)` **per
  one MXU**. Both MXUs have nominal 1,024 scalar products per target cycle;
  for aggregate dual-MXU throughput divide by `2048 × T`. Count padded
  issued products separately. This is a structural nominal denominator,
  not a calibrated sustained roofline.
* `VPU source-useful fraction = source-valid lane operations / (16 × T)` for
  the applicable 16-lane elementwise operation mix. Keep reduction and
  conversion throughput classes separate until qualified.
* `npu_model broad busy duty = model unit-active cycles / T`. Model event
  coverage includes operations beyond source-valid computation and is not
  automatically equivalent to the FireSim RTL signal.
* The 15-event U250 bitstream samples three RTL activity bits in each target
  cycle: bit 0 MXU0 `computeBusy`, bit 1 MXU1 `computeBusy`, bit 2 VPU busy.
  Its mutually exclusive `atlas_bin_0..7` histogram sums to the ROI cycles.
  MXU0 duty is bins 1+3+5+7 divided by ROI; MXU1 duty is bins 2+3+6+7;
  VPU duty is bins 4+5+6+7. Simultaneous MXU0+VPU duty is bins 5+7;
  all-three overlap is bin 7. Correct the one measured idle tail cycle in
  bin 0 when raw C00 ROI is one cycle longer than DBG1. A busy cycle says
  nothing by itself about useful lane or MAC occupancy within that cycle.
* Host staging, immutable weight uploads, halted image changes, and DMA
  transfer time must be accounted for in an end-to-end inference denominator.
  A compute-only DBG1 percentage cannot be extrapolated to whole-model
  throughput.

## Measured comparison, with scope fixed

| System and source workload | Target ROI cycles | Unit activity or memory duty | Source-useful nominal fraction | Qualification |
| --- | ---: | --- | --- | --- |
| npu_model, **full gate** M50×N2048×K720, 32 resident images, all MXU0 | 365,312 summed | MXU0 78.57%; MXU1 13.49% relayout; VPU 55.90% | MXU0 19.71% = 73,728,000 / (1024×365,312) | Two seeds, exact output/state; upload time omitted; older gate fixture |
| npu_model, same full gate split across MXU0/MXU1 | 320,960 summed | MXU0 75.23%; MXU1 31.84%; VPU 63.63% | Both arrays aggregate 11.22% = 73,728,000 / (2048×320,960) | Two seeds, unit-specific exact oracles; upload time omitted |
| npu_model, true 302-site TorchAO-chain connected expert MLP **one down output tile** | 206,572 summed | Model program-window busy is not a matched RTL event | MXU0 **45.61%** = 96,468,992 / (1024×206,572) | 66 images, two seeds, exact full 1 MiB VMEM; zero DMA; host uploads omitted |
| npu_model, source-value K720 isolated MXU0 / MXU1 gate | 1,825 / 2,506 | Model broad busy 92.16% / 62.69% | MXU0 39.45% / MXU1 28.73% | Independent unit arithmetic oracles; zero DMA |
| npu_model, true-chain expert SiLU×up VPU isolate | 30,045 | Model broad VPU busy 70.72% | VPU **68.16%** = 327,680 / (16×30,045) | BF16 staged isolation; two seeds, exact oracle; zero DMA |
| npu_model, connected attention V3 diagnostic | 16,688 | Model broad MXU0 84.4%; VPU 89.7% | MXU0 **10.16%** = 1,735,680 / (1024×16,688) | Padded issued products 3,473,408; no qualified dual-useful overlap |
| npu_model, full-size vision layer-0 q_proj **bias-free contraction** M1024×N768×K768 through modeled DRAM | 32,752,444 | MXU1 model computeBusy 4.27%; DMA busy 95.36% | MXU1 **1.80%** = 603,979,776 / (1024×32,752,444) | All 786,432 BF16 words match independent ordered MXU1 oracle; bias/quantizer excluded; model DRAM path uncalibrated to U250 |
| npu_model, same full-size vision contraction with compiler A-resident reuse | 19,167,997 | MXU1 model computeBusy 6.70%; DMA busy 93.83% | MXU1 **3.08%** = 603,979,776 / (1024×19,167,997) | Seed 317 exact against same full oracle; seed 719 still running; static transfer 24,379,392 B versus baseline 42,467,328 B |
| Physical U250, compiler K32 resident diagnostic, queue 4050 | 474 | MXU0 RTL 19.83%; MXU1 0%; VPU 54.85%; overlap 0% | Not source-count qualified in this receipt | Exact 512 output words; corrected bins `[120,94,0,0,260,0,0,0]`; no Atlas DMA |
| Physical U250, older-quantization K64 down diagnostic with Atlas DMA→DDR3, queue 4051 | 16,036 | MXU0 RTL 1.17%; MXU1 0%; VPU 2.44%; overlap 0% | MXU0 **0.399%** = 65,536 / (1024×16,036) | Exact output and input words; corrected bins `[15457,188,0,0,391,0,0,0]`; observed DMA request counts unavailable |
| Physical U250, true-chain N128 gate baseline resident diagnostic, queue 4052 | 20,116 | **MXU0 RTL 42.99%; MXU1 15.55%; VPU 62.52%; triple overlap 13.12%** | **11.19% per MXU** = 2,304,000 source-valid MACs / (1024×20,116); also 11.19% of aggregate two-MXU peak | All 4,096 output words exact; DBG1=20,116/C01=2,855; corrected bins `[4264,3056,84,136,6852,2816,268,2640]`; zero Atlas DMA |
| Physical U250, same true-chain N128 gate with compiler lookahead, queue 4053 | **18,948** | **MXU0 RTL 45.64%; MXU1 16.51%; VPU 66.46%; triple overlap 13.47%** | **11.87% per MXU** = 2,304,000 / (1024×18,948); also 11.87% aggregate | Same exact 4,096 output words and input hashes; C01=2,947; corrected bins `[3340,2836,44,136,6520,3124,396,2552]`; zero Atlas DMA |

The true-chain N128 pair is the **first physical U250 three-unit
measurement** for compiler-generated SmolVLA diagnostics. Both variants
exactly match the earlier Sophia Lake board, two-seed npu_model, and FireSim
metasim DBG1/C01 pairs on the same resident programs. The lookahead program
saves 1,168 target cycles (5.81% less time, 1.06164× speedup) and preserves
the validated source output. That parity qualifies these target cycle
counts; it does not make the 32-image full gate or a DRAM-backed layer
physically measured. The 4,608,000 N128 source-valid MACs are split
evenly between MXU0 and MXU1, as pinned by Merlin's source/model receipts;
they are not counted by the FPGA hardware. The source-valid fraction above
combines that fixed source work with the **measured** physical target cycles.

For physical evidence, use Chipyard task receipts
`docs/atlas-firesim-u250-evidence/u250-physical-k32/receipt.json`
(commit `3e001893`) and
`docs/atlas-firesim-u250-evidence/u250-physical-k64-dram/receipt.json`
(commit `ed7b6489`). The N128 baseline and lookahead compact receipts are
tracked in that task at
`docs/atlas-firesim-u250-evidence/u250-physical-n128-baseline/receipt.json`
and `docs/atlas-firesim-u250-evidence/u250-physical-n128-lookahead/receipt.json`
(Chipyard commit `0ac6daa4`); raw logs are under `.tmp/physical-u250/4052/`
and `4053/`. The pinned parser
`scripts/atlas-firesim-u250-n128-receipt.py` validates output words,
DBG1/C01, C00 markers, bin correction and bound source-work hashes.
The two N128 **metasim** receipts and output proofs are in this branch under
`evidence/true-chain-gate-cross-system-20261111/`. Metasim is a Verilator
execution of the FireSim-generated design; it is not the physical U250.
The physical K32/K64/N128 queue jobs emitted validated UART output and
counters, but their post-UART HTIF software exits timed out. They qualify
the bounded Atlas kernel ROIs, not clean full host-program completion.

Managed evidence roots at this checkpoint:

* Full and mixed gate compiler/model receipts:
  `/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/merlin/examples/atlas/whole-model/fixtures/`.
* Source-useful unit and vision measurements:
  `/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/merlin/examples/atlas/whole-model/unit_utilization/README.md`.
* True-chain connected MLP compiler-pass comparison:
  `/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/merlin/examples/atlas/whole-model/CONNECTED_MLP_RESIDENT_ACTIVATION_RESULTS.md`.
* Physical U250 compact receipts and raw task evidence:
  `/scratch/agustin/chipyard/tasks/atlas-firesim-u250/chipyard/docs/atlas-firesim-u250-evidence/`
  and `/scratch/agustin/chipyard/tasks/atlas-firesim-u250/.tmp/physical-u250/`.

## What the available U250 bitstream can establish

The routed 15 MHz FPGA **host-clock** U250 bitstream (SHA-256
`b200bf8a572b4ee97376d5645cf86190ac8382d054f2eca74acfb39ef3dc3174`)
is already running physical Atlas kernels on garden. It carries the eight
RTL occupancy bins, target cycle markers, MXU0/MXU1 command-issue and
data-busy events, and VPU command-issue events. The target clock specified
in the FireSim metadata is 500 MHz simulated Atlas time; 15/25/50 MHz
refer to candidate FPGA host clocks and cannot be substituted for an Atlas
silicon clock or used to infer wall latency directly. This 15-event image
does **not** expose exact passive Atlas DMA A/D counts or ROI-gated FASED
transactions. A separate 25-event 15 MHz build is in progress to add DMA
request/response counters without changing taped-out Atlas datapath RTL.

The strongest same-program hardware comparison at this checkpoint is the
true-chain N128 pair. FireSim metasim predicted the baseline and lookahead
20,116/18,948 cycles and MXU0/MXU1/VPU RTL busy
42.99/15.55/62.52% → 45.64/16.51/66.46%; **physical U250 confirms both
outputs, cycles and eight-bin duties exactly**. Triple overlap rises from
13.12% to 13.47%. Both kernels are resident and perform zero Atlas DMA in
the measured interval, so this is a scheduling comparison rather than a
DDR3 throughput result.

For the **near-80% full gate**, the existing bitstream can measure an
equivalent eight-bin RTL histogram once 32 source-bound images are rebuilt
with the compiler's `profile-kernel-cycles=true` C00 markers. The currently
packaged mixed-MXU full-gate images have **zero C00 reads**; the 15-event AutoCounter
has no ROI without those markers. The profiled recompile must first pass
the same 32-launch exact output and retained-VMEM model proof. A physical
host loader must then stage the initial 94,208-byte activation, upload
immutable FP8 weights at the three phase boundaries, reload each IMEM after
halt while retaining VMEM, and validate all outputs. The one-MiB VMEM and
largest 5,700–5,772-byte program fit the existing bitstream's budget.
The all-MXU0 78.57% variant has a compile manifest and model proof but its
32 binaries are absent from the current local worktree; regenerate them
from the pinned source before the physical comparison. The mixed 75.23%
MXU0-busy variant has all 32 packaged images available.
The 78.57% npu_model **broad busy** is a test hypothesis, not a
numerical forecast for RTL `computeBusy`: these event definitions differ and
this full gate has not run physically. The direct comparison to save is
`287,040/365,312` model broad MXU0 busy versus
`sum_physical_mxu0_computeBusy / sum_physical_DBG1` for the same 32 images,
with each phase's upload time separately reported. Sum bins **after** each
ROI boundary correction; also derive a matched **model compute-only** event
for comparison with RTL `computeBusy`. Save MXU1/VPU duty, pairwise overlap,
triple overlap, useful MACs/cycle, exact output hashes, and target C01. Only then
can the physical 70–80% activity claim be made for this gate. A 70–80%
**source-useful** claim requires 717–819 valid MACs/cycle for one MXU,
whereas this existing full gate achieved 201.82 valid MACs/cycle in model.

The full-size vision q_proj DRAM experiment is a separate bottleneck. Its
compiler baseline transfers 42,467,328 bytes across 39,168 DMA
operations for only 2,949,120 logical input/weight/output bytes; the model
spent 31,232,925 cycles DMA-busy. The compiler's A-resident variant reduces
static transfer volume to 24,379,392 bytes and its first exact full-output
model replay takes 19,167,997 cycles (41.48% fewer); the second seed remains
pending. This raises source-useful MXU1 nominal fraction from 1.80% to
3.08%, still memory dominated. On the **configured direct-AXI
npu_model link only**, an ideal 2 bytes/cycle and the minimal logical bytes
give at least 1,474,560 transfer cycles and a conditional 40% full-ROI MXU1
nominal ceiling before compute/control. Reaching 70% under that same
traffic assumption requires at least 3.5 bytes/cycle or less boundary
traffic through fusion/reuse. This is **not a U250 or silicon ceiling**:
the physical SerialTL→FASED DDR3 path has materially different latency
(the K64 diagnostic took 16,036 U250 versus 6,280 direct-AXI model cycles).
The 25-event image and a full-size physical run are needed to calibrate it.

## Reproduction and next comparison

The full-gate reproducer and exact source/compile/model receipt paths are
documented in the unit-task `GATE_FULL_PHASE_COMPILER.md` and
`GATE_FULL_THREE_PHASE_MIXED_COMPILER.md`. Reproduce via
`prepare_gate_full_three_phase.py` and
`profile_gate_full_three_phase_same_core.py`; select
`--atlas-bringup-no-dram` for every generated image. The compiler-owned
connected MLP scheduling ablation is in the compiler task's
`CONNECTED_MLP_RESIDENT_ACTIVATION_RESULTS.md` (commit `71482478d`): same
interleaved source IR, default 251,098 cycles, precise slots 245,100,
precise slots plus next-weight prefetch **206,572**, all two-seed full-VMEM
exact. The phase partition, activation prepack, and gate/up interleave
remain generator-chosen; the precise resident slots and legal next-weight
prefetch are Atlas-MLIR pass choices enabled by one Merlin flag. That result
is one connected output tile, not a full layer.

The next physical comparison should run the exact compiler-generated full
gate with 32 bounded ROIs once the profiled recompile passes model proof and
the queue runner can preserve VMEM and upload immutable
weights across halted images. For DDR3 performance tuning, run the
full-size source-value vision contraction and connected expert/attention
segments with **actual Atlas DMA** after exact A/D counters are available.
Report both useful throughput and eight-bin overlap for each unit, plus
DMA bytes, target cycles, host staging, and image boundaries. No complete
SmolVLA 1+10+1 action-chunk compiler execution has been qualified yet.
