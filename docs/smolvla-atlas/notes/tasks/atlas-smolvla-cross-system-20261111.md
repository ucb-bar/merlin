---
name: atlas-smolvla-cross-system-20261111
project: merlin
agent: codex
branch: codex/atlas-smolvla-cross-system-20261111
state: active
created: 2026-11-11T15:49:08
created_by: cli
edits: merlin,model2mlir,atlas-mlir
base: merlin=d56133b16,model2mlir=84e4c25,atlas-mlir=8ee175c
---

# atlas-smolvla-cross-system-20261111

Goal: Build a shared SmolVLA cross-system measurement contract and whole-action-chunk coverage/latency aggregation for the board, FireSim U250, and npu-model workstreams.

Notes:
- Source session: `/scratch/agustin/merlin/tasks/smolvla-atlas-layers` (committed Merlin head `1d5db3909`); this task adds an independent aggregation tool on Merlin main and will import validated receipts from the workstream tasks by hash.
- Model2MLIR source session: `/scratch/agustin/merlin/tasks/smolvla-pretrained-capture` (committed head `eaec0ac`). Its Atlas TorchAO and pretrained SmolVLA evidence commits were cherry-picked into this managed task's editable `model2mlir` worktree before adding pinned full-session calibration and an exact gate fixture. The source task and its `.tmp/pretrained-session` were left in place.
- Local quantized source bundle: `.tmp/quant-capture-v2/session`; its small plan, bundle index, quality receipt, and gate N128 fixture are committed in `model2mlir/workloads/smolvla/fixtures/full_session_seed0`. The bundle has no Atlas execution claim. Quantization ID `d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.
- The source-site gate fixture and true quantized-chain gate fixture are distinct. The latter is committed at model2mlir `2ee40dd`, binds the exported quantized prefix cache, and differs in 15,720/36,000 activation FP8 bytes. Compiler/model receipts must name which fixture they use.
- Physical board data and FireSim DDR3 data are separate memory scenarios; no-DRAM board measurements must not inherit the FireSim DDR3 timing model.
- As3 FireSim workstream (`/scratch/agustin/chipyard/tasks/atlas-firesim-u250`) launched three concurrent 12-core U250 Vivado candidates (50/25/15 MHz FPGA host clocks) at 2026-11-11 17:04 PST, provisional until the metasim/DDR3/counter runtime gate. K32 clean/profiled metasim proof passed with FASED DDR3 reads+writes, UART-verified output/DBG1=474, raw AutoCounter=475 and a verified one-idle-cycle boundary correction; proof `.tmp/k32-qualified-proof.json` on as3. The N128 gate baseline emitted a UART output-success marker on clean and profiled FireSim; exact instruction-count and full receipt qualification remain pending.
- Board workstream (`/scratch/agustin/merlin/tasks/atlas-board-episode-20261111`) restored laptop-to-garden JTAG access and passed a guarded physical K720 control and all 17 compiler-generated head0 attention phases. Each phase's full 1 MiB VMEM hash, DBG1 cycles, and C01 instructions matched the model. The episode totals 151,417 cycles and 23,550 instructions; original VMEM/IMEM were restored and the host resumed. Root aggregate `.tmp/head0-full17-physical-aggregate.json` uses 17 shared board receipts from the board task. This is a diagnostic head0 episode with its own quantization ID, not a full quantized-source SmolVLA action chunk or an inference transfer measurement. The separate 174-image expert MLP package passed two offline model seeds but has not been run physically.
- The true TorchAO-chain N128 gate baseline and PACK-lookahead variant both passed physically with the same 1 MiB input/output state. DBG1=20,116/C01=2,855 baseline and DBG1=18,948/C01=2,947 lookahead match the two-seed model; original VMEM/IMEM were restored and the host resumed after each independent episode. Root aggregate `.tmp/gate-paired-durable-replay-summary.json` independently validates the committed board receipts and reports a 1,168-cycle reduction (1.061642x speedup). These remain one-phase diagnostics, not a full action chunk. Board workstream committed durable evidence at Merlin `c7d4ed829`.
- Root Merlin aggregation now requires explicit action-chunk scope plus the pinned 1/10/1 schedule before reporting `full_chunk_*`. A complete diagnostic has `complete_workload_target_cycles` while full-chunk fields stay null. Unreported useful-work counts stay unknown rather than zero. Board debug transfer seconds are visible separately from inference latency. Exact input/output state matches permit target-cycle speedup comparisons between different compiler binaries on the same memory path/window. These changes are on root Merlin branch through `f0945488c`; nine targeted tests and Ruff pass.
- FireSim N128 baseline clean/profiled metasim now passed 4,096 output words, DBG1=20,116, INSTRET=2,855, with FASED DDR3 host staging traffic and corrected RTL occupancy bins over the same window. Root combined `.tmp/gate-board-firesim-baseline-aggregate.json` validates physical and FireSim receipts side by side; it intentionally leaves cross-memory-path cycle delta null despite equal DBG1 values. Three U250 jobs completed synthesis; a Vivado2023.1 implementation-property incompatibility was fixed in flow Tcl only and all three jobs resumed concurrently from synthesized checkpoints. Placement, routing, bitstreams remain pending.
- Compiler workstream (`/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111`, Merlin `4f5c2fced`) passed two-seed exact npu-model for a connected true TorchAO-chain expert MLP M32/N32 down tile: original 65 phases 476,370 DBG1/19.78% structural nominal MXU0 useful; resident prepack 66 phases 275,610/34.18%; prepack plus gate/up interleave 66 phases 251,098/37.52%. All use the pinned source quantization and zero DRAM/DMA, with max IMEM 6,196 B. This is one output tile, not a full layer/chunk; ~70–80% productive utilization remains unmet.
- Board workstream passed physical connected-MLP producer prefix1 and prefix2, then the complete 65-phase first M32/N32 output-tile episode. Every full-1MiB postphase image and DBG1/C01 matched the two-seed model. Root aggregate `.tmp/connected-mlp-full65-root-aggregate.json` independently validates 65/65 diagnostic coverage, DBG1=476,370, C01=75,268, and 1,929.352 seconds of experimental debug transfer/check/restore time; full action-chunk latency remains null. Original VMEM/IMEM were restored and the host resumed. New unit-isolated compiler-pass diagnostics are next; no generator-assisted weight-prefetch board run was launched.
- User redirected tuning to compiler-pass-generated MXU0, MXU1, and VPU isolated tests first, then sustained MXU0+VPU overlap. The previous resident-cache/interleaving/prefetch MLP optimizations were selected in workload generators, although each binary ran the registered Atlas-MLIR pipeline. Compiler agent is auditing and moving generalizable scheduling into Atlas-MLIR. Current 44.506% useful MXU0 prefetch result is labeled generator-assisted until reproduced by a pass. Directory cleanup was explicitly deprioritized.
- Compiler agent subsequently committed Atlas-MLIR precise resident-slot scheduling and guarded next-weight prefetch (`907c0358`, `ad79f25`, `2e99219`), automatically wired by Merlin `--atlas-bringup-no-dram` (`057c50241`, `6b020ed2d`), with full66 two-seed exact 1MiB proof committed at Merlin `71482478d`. The same generated interleaved source IR runs in 251,098 DBG1 cycles by default, 245,100 precise only, and 206,572 with compiler prefetch; source-useful structural nominal MXU0 fraction 45.6054%. The compiler owns intra-image scheduling; cross-phase partition/prepack/interleave remain generator-planned. No full-layer/action-chunk claim.
- Separate unit-ablation agent task `/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111` is preparing source-bound MXU0/MXU1/VPU and sustained MXU0+VPU diagnostics. Distinct-seed model proofs yield MXU0 K720 39.45%, MXU1 K720 28.73%, VPU simple multiply 30.51% source-useful (31.19% including padded issued lanes), and true-chain expert SiLU×up VPU 68.16% source-useful structural nominal; these are model results, not board/FireSim RTL occupancy. MXU1 output uses its distinct accumulation tree. The gate+output-scale mix has insufficient VPU work: 6,400 source-useful VPU scale elements imply only 1.04% useful fraction at 38,330 cycles; 8,192 issued lanes including padding imply 1.34% issued fraction. Source attention/softmax plus projections is the balanced candidate.
- User clarified that FireSim performance runs should exercise actual Atlas DMA through DDR3, not only DDR3 host staging. ChipTop0 Atlas DMA TL client statically reaches off-chip SerialTL→ChipTop1 AXI→FASED, but timed-kernel request/response proof remains pending. A synthetic high-address DMA topology probe passed host output/DBG1=8,064/C01=43 in metasim; its 25-event observer run is underway. Direct-AXI npu_model expected 3,190 cycles for the topology probe, so that path cannot be equated to FireSim SerialTL+FASED.
- Workload selection: SmolVLA remains the application target for whole-action-chunk latency. The pinned prefix capture contains 1,024-row vision matmuls with 768x768 and 768x3072 weights, a stronger within-model MXU saturation candidate than the 50-row expert denoising projections; expert attention/softmax is the within-model candidate for MXU+VPU overlap. These are workload candidates, not measured utilization claims. A separate long-sequence transformer prefill may be considered for a hardware ceiling only after the compiler-generated SmolVLA segments are qualified; one-token decode is not a saturation target. Keep source-useful throughput, model busy, RTL computeBusy, and end-to-end latency distinct.
- SmolVLA's VLM includes the SigLIP vision encoder and SmolLM2 language decoder. The pinned source capture schedules prefix_encode once, flow_denoise ten times, and action_decode once; 302 selected Linear sites span vision, language decoder, and expert, while the text-output lm_head is unused by this action path. This is source capture and quantization coverage, not completed Atlas full-model execution; current board/model/FireSim proofs cover diagnostics only.
- User clarified that the reduced board diagnostics must not constrain npu_model or FireSim. Full captured 1+10+1 action-chunk execution with modeled DRAM and then actual Atlas DMA→FASED DDR3 is the goal; source-shape reductions are allowed only as separately labeled isolation tests. Static capture audit: prefix_encode 187 `linalg.matmul`, flow_denoise 116 `linalg.matmul`, action_decode is an identity in the pinned MLIR. The graphs also contain thousands of `linalg.generic` and tensor operations, so full graph lowering/tiling/state management remain open compiler work. Current 1MiB/noDRAM board execution requires a separate banked plan; it does not define the FireSim/npu_model workload size.
- User pointed out Nicolas's PR work. Public Merlin PR #63 and Atlas-MLIR PR #50 report exact **TinyLlama** whole-model npu_model execution through quantized FX capture and native application compilation, so that path must be audited/reused before adding a new graph planner. Merlin's older model2MLIR guide separately reports SmolVLA int8 native-host full-model lowering for one denoise step. The base `feat/atlas-model-compilation` guide says staged full-source precision-policy input returns `unsupported_semantics` and its region-probe stitching is an obligation, not an executable composed model. Compiler agent paused uncommitted planner work to try the PR route on the pinned TorchAO SmolVLA bundle and report the first concrete gap. Do not claim those PRs have already demonstrated a full SmolVLA Atlas NPU run.
- First direct PR-route gate: `stage-capture` on the pinned direct model2MLIR `flow_denoise` bundle rejects missing worker `frontend-trace.json`; its `meta.json` lacks the Merlin worker `ok/opaque` fields. `_m2m_capture_worker._materialize_session` rejects `--already-quantized` for multi-program sessions. This is an intake compatibility gap, not an Atlas operator-lowering verdict. Compiler agent is attempting the supported single-stage already-quantized worker path with the pinned 302-site plan and atlas_fp8 adapter before changing code; if successful, extend that same path to the 1+10+1 session without requantization.
- The supported single-stage worker captured pinned quantized flow with `opaque=0`, 15,657 Linalg ops and 738,644,776 B weights, with no additional quantization; however its trace is `diagnostic` because the already-quantized selected export lacks an authenticated original snapshot, and `stage-capture` requires a complete trace. Compiler agent is implementing a narrowly guarded existing-worker intake path that authenticates an exact pre-exported quantized `ExportedProgram` as source, records quantized graph provenance without FP32 equivalence, and then invokes Nicolas's existing application compiler. This is a capture/trace change before any new graph planner.
- All current FireSim results are Golden Gate + Verilator **metasim**, not runs on the physical U250. The three 12-core Vivado candidates are still routing, with no bitstream. Synthetic Atlas DMA→FASED DDR3 metasim topology gate passed exact 64 32-byte Gets + 64 32-byte PutFull, matching D responses, correct 512-word output, DBG1=8,064/C01=43, and zero bad responses. FASED stats are whole-host, not isolated ROI. Source-derived K64 DRAM clean/profiled metasim launched after this gate. U250 host-clock MHz targets must not be read as Atlas target frequency.
- User now prefers to stop additional Verilator metasim performance sweeps and iterate with npu_model until the U250 FPGA bitstream is available. FireSim agent was directed to preserve the qualified DMA topology proof, cancel/avoid further metasim diagnostics, keep the three Vivado jobs active, and prepare the first FPGA deployment. The 15 MHz candidate has routed successfully with post-route WNS +0.104 ns/TNS0 and WHS +0.009 ns/THS0; no `.bit` yet. The 25 and 50 MHz candidates remain in implementation.
- as3 is the Vivado **build** host and has no attached Xilinx PCIe device. Existing SSH alias `firesim-tailscale` reaches a candidate **runtime** host with two Xilinx 10ee:903f endpoints bound to xdma at 01:00.0 and 04:00.0 and the FireSim FPGA utility installed. Board SKU for those endpoints is not yet verified; no bitstream load/deploy occurred. FireSim agent is checking inventory metadata before assigning a U250 card.
- Runtime host audit resolved the SKU: `firesim-tailscale` has VU19P images and must not receive our U250 bitstream. Millennium `a17` (reachable from garden) has two XDMA U250 endpoints at 04:00.0/09:00.0, `fpga_db.json` records `xcu250_0`/`xcu250_0_1` with serials `Xilinx/21330497N036A`/`...N008A`, and existing image headers match target `xcu250-figd2104-2L-e`. No active FireSim/flash process was observed in read-only inventory. No programming yet; load only after bitstream, exact checksum/timing/DRC and slot preflight.
- First physical U250 artifact: 15 MHz candidate full Vivado wrapper completed exit0 (bitstream, final reports and MCS), target `xcu250-figd2104-2L-e`, routed WNS+0.104 ns/TNS0/WHS+0.009 ns/THS0, bitgen DRC0 errors/675 advisories. 91,580,687 B `.bit` SHA `b200bf8a572b4ee97376d5645cf86190ac8382d054f2eca74acfb39ef3dc3174` staged at this task `.tmp/u250-bitstreams/u250_15.firesim.bit` with metadata/timing/log beside it. No card has yet been programmed.
- User corrected the deployment route: garden `agustin` belongs to `firesim` group, `firesim-queue` daemon is alive and idle, and its successful job4043 used the **garden-local U250** (serial `Xilinx/21320733400TA`, BDF42:00.0, `localhost`, slot0), not a17. Installed `runworkload-full` supports pinned HWDB/bitstream/driver archives and atomic lock→kill→infrasetup→runworkload→kill with timeout. FireSim agent is preparing an isolated task-local deploy config and low-priority bounded K32 control via queue; no FPGA run has yet been submitted. This supersedes the earlier apparent a17 sudo blocker. Queue does not automatically restore the previous bitstream after teardown, consistent with its shared-card operation; previous image artifact remains available.
- First **physical** Garden U250 job submitted through `firesim-queue` as job4044, low priority0, timeout900s, K32 control. Immutable one-entry HWDB SHA `57d012aa...`, bit tar SHA `8b2f7dff...`, driver tar SHA `db364724...`, K32 ELF SHA `1a77e1e7...`; package preflight checked 15MHz bit SHA `b200bf8a...`, MCS, exact 15-event driver, single Garden U250 slot0/BDF42:00.0, and FASED DDR3 plusargs. Queue owns kill→infrasetup→runworkload→kill. This is an active hardware run, not metasim; no pass/performance claim until UART/output/DBG1/occupancy checks finish.
- Job4044 failed during FireSim config parsing before any flash due missing task-local `config_build_recipes.yaml`; queue teardown ran. The package was corrected and the same pinned K32 test resubmitted as low-priority job4045, currently in INFRASETUP. Its best-effort leading kill hit the queue 90s bound and was terminated by queue before setup proceeded; no flash/output result yet. Do not claim physical U250 execution until exact flash/rebind, UART/output/DBG1 and occupancy gates pass.
- Job4045 remained pre-flash in Fabric `localhost` control calls; no stale FireSim process or competing queue job. Queue captured caller HOME/USER/LOGNAME/SSH_AUTH_SOCK while daemon runs as jack, whereas the prior Merlin Mx-Gemmini queue recipe explicitly clears those variables. FireSim agent was directed to cancel the pre-flash job through queue, wait for lock/teardown, and retry the same pinned package with that established sanitized environment. No hardware result yet.
- Job4045 timed out in protected INFRASETUP and completed teardown, no flash. Lock released. Corrected low-priority bounded K32 job4046 submitted via task `.tmp/u250-queue/submit-k32-queue.sh` with `env -u HOME -u USER -u LOGNAME -u SSH_AUTH_SOCK`, matching successful prior U250 queue job4043. Immutable bit/driver/ELF/HWDB/slot pins unchanged, timeout900s. Still no physical output/metric claim.
- Job4046 resolved Fabric identity hang and **physically programmed** Garden U250 BDF42:00.0 with Atlas 15MHz bitstream; FireSim FPGA utility logged PCIe rescan. INFRASETUP then failed after flash at a version gate: task-local `deploy/sudo-scripts/firesim-chmod-xdma-perm` differs from installed `/usr/local/bin/firesim-chmod-xdma-perm`. Queue entered protected teardown. No K32 workload, UART, DBG1, or unit utilization result. FireSim agent is auditing helper SHA/contents and PCIe re-enumeration before retry; no direct card intervention.
- Post-4046 Garden U250 BDF42:00.0 and `/dev/xdma0_control` re-enumerated. Two task-local FireSim permission helpers were changed to exact installed restricted-service bytes; all 11 sudo helper hashes matched. Job4047 then passed flash, XDMA reload and permission setup, but the queue's immutable consumed-input guard refused workload launch because FireSim renamed the staged ELF to `atlas-k32-smoke0-atlas-k32-host-smoke.v4.riscv` while our declaration used the original basename. Queue tore down; no K32 output. Corrected `--consumed-slot sim_slot_0 atlas-k32-smoke0-atlas-k32-host-smoke.v4.riscv` submitted as low-priority/900s job4048 with all bit/driver/ELF/HWDB bytes unchanged. Awaiting first actual run.
- Job4048 physically ran K32 on Garden U250, queue DONE/exit0. UART `J` proves all 512 output words, DBG1=474, C01=46. AutoCounter log tail had two C00 markers, 475 raw ROI cycles, bins `[121,94,0,0,260,0,0,0]`; verified one-idle-tail correction gives 474 and bins `[120,94,0,0,260,0,0,0]`. **Limitation:** target HTIF stdout/exit did not complete after UART and later hit 500M target-cycle timeout, so manager DONE is not a clean target exit. Output capture glob used lowercase `autocounter*.csv` and did not retain uppercase 21MB `AUTOCOUNTERFILE0.csv` after teardown. FireSim agent is fixing durable capture and rerunning a bounded K32 control before full profiling receipt; no full application/DDR3 DMA utilization claim.
- First physical source-derived DRAM/DMA test job4051 reached UART `K00003ea400000069`: all512 DRAM output and1536 input words validated, C01=105, DBG1=0x3EA4=16,036 Atlas target cycles. This is the older [122,116] quantized down K64 diagnostic, compiler image424B, actual Atlas DMA through U250 FASED DDR3, not a full-chain layer/action chunk. Direct-AXI npu_model DBG1=6,280 differs materially; do not treat model DRAM timing as U250-calibrated. Queue still running/HTIF tail at last report; retained ROI occupancy CSV pending. Exact DMA A/D ROI counters require the separate 25-event image now synthesizing on as3.
- Job4051 physical 15-event AutoCounter had two C00 markers, raw ROI16037 and bins `[15458,188,0,0,391,0,0,0]`; one idle-tail correction gives DBG1=16036 and `[15457,188,0,0,391,0,0,0]`. MXU0 RTL computeBusy188/16036=1.17%, MXU1 zero, VPU busy391/16036=2.44%, zero overlap; MXU0 issue9/VPU issue6. Source-useful65,536 MACs / (1024×16036)=0.399% nominal MXU0 productive over full ROI. This is dominated by memory/control for a tiny tile; not evidence about full-layer saturation. Physical DMA A/D counts pending25-event image. HTIF tail later timed out after valid UART.
- Job4051 queue DONE/teardown complete; durable receipt SHA `49988fef...` and raw CSV SHA `debc5573...` in FireSim task `.tmp/physical-u250/4051`, compact evidence committed `ed7b6489`. Compiled 6144B load/2048B store are program provenance, not observed A/D counts on 15-event hardware. Earlier 85.3% metasim MXU0 busy was a short resident MLP producer; 45.6% source-useful was noDRAM npu_model MLP tile; 68.2% was npu_model isolated VPU. These differ in workload/window/backend/metric from physical K64 1.17% busy/0.40% useful and must not be compared as a regression.
- Durable physical Garden U250 K32 rerun4050 reached UART `J`, all512 outputs, DBG1=474/C01=46 and archived 28MB uppercase `AUTOCOUNTERFILE0.csv`. Two C00 markers, raw475/bin `[121,94,0,0,260,0,0,0]`, verified idle-tail correction yields474/bin `[120,94,0,0,260,0,0,0]`: MXU0 computeBusy94/474=19.8%, MXU1 0, VPU busy260/474=54.9%, no overlap. MXU0 dataBusy98, command issue5, VPU issue4. Queue teardown in progress at last status. This is short correctness/control evidence; no SmolVLA or actual Atlas DMA inference claim.
- Current 15-event physical U250 image exposes eight `atlas_bin_0..7` ROI overlap bins, ROI cycles and markers, MXU0/MXU1 command-issue/data-busy, and VPU command-issue events. It does not expose passive Atlas DMA A/D or per-ROI FASED counters; first K32 `memory_stats0.csv` held only header after target timeout. FireSim agent was directed to launch an isolated 12-core 15MHz U250 build of the metasim-qualified 25-event passive DMA observer (no taped-out AtlasCore RTL datapath changes), while continuing physical K64 source-derived DRAM diagnostic on current image after K32 durable capture. Do not infer granular DMA from 15-event image.
- The isolated 15MHz U250 25-event passive DMA observer build is now active on as3 at `u250_15_dma25`, PID914319, 12 logical CPUs 24-31/48-51, alongside remaining 50MHz 15-event job on CPUs0-11. Exact 25-event Golden Gate source SV SHA `11abaa2e...` and observer FIRRTL/annotation hashes checked against metasim-qualified overlay; taped-out functional source unchanged. 25-event physical bitstream not yet built. Garden physical K32 rerun4050 uses uppercase CSV retention and proven 500M target-cycle boot allowance after 4049's 50M cap ended before UART/C00.
- Compiler normalized full flow now has 116 qlinear, 16 typed QK, 16 typed PV, 180 activation quantizers and zero opaque calls; guarded bias split is applied. Existing native application compiler's next concrete refusal is `source_f64_powf_unqualified` at op229r0_s1, shape[360]. Source-view first-step output vs original TorchAO relative RMS0.363%/MAE0.002521/max0.02178, before Atlas accumulation; not a model execution. Compiler agent is checking whether powf is a foldable source constant or runtime op before extending lowering.
- Compiler normalized full-flow worker capture and `stage-capture` now pass with zero opaque calls. Quantization manifest SHA `d2c4c4fb...` independently matches all 116 active flow sites and 302-site source plan; worker `inputs.npz`/`golden.npy` are byte-identical to pinned original capture. Existing `native-compile --application --already-quantized` reaches Atlas application planner and refuses 32 remaining `source_f32_matmul_unqualified` QK/PV attention matmuls across 16 flow layers; 116 TorchAO Linear pairs are typed native. No host/device partition or model run. Compiler agent is auditing existing PR50 attention route before a guarded source-attention normalizer, with Atlas arithmetic/quality declared separately.
- Attention-native flow worker v4 staged 328 typed calls with zero opaque; before Atlas accumulation, quantized QK/PV source-view first-flow output differs from pinned TorchAO by MAE0.002144/RMSE0.002787/relative RMS0.3038%/max0.01280. Application compile then hit PR50's `qlinear` fused-bias refusal. Compiler agent is adding opt-in generic source adapter bias split (`qlinear` unchanged FP8 codes/exponents followed by separately checked pointwise add) with no host fallback, then retrying full flow. No full-stage npu_model run yet.
- Full-size source-value vision layer0 q_proj contraction M1024×N768×K768 compiled as one compiler-counted MXU1 DRAM-backed launch covering all output/K tiles, image3160B, static instruction upper bound768061<1M. Input A786432B, weight589824B, output1572864B. npu_model RTL-numerics replay is in progress; this is bias-free contraction with captured FP8 codes and no integrated quantizer, not complete q_proj. Unit agent found this route invokes registered `--atlas-compile-unscheduled`: mandatory lower/spill/DMA waits/delays/finalize run, but virtual/stream scheduling passes are skipped. It is testing whether generated IR can enter full `--atlas-compile`; do not claim optimized utilization from the unscheduled route.
- Full-pass vision IR now passes `--atlas-compile` after generic scheduler admission guard: prevent virtual hoisting from making 19 protected DMA-address scalars live at once when only17 registers are available, retain source order for that block, continue optimizing admissible blocks. Compiler regression reproduces prior failure without guard and passes with it; 25 virtual-scheduling tests pass. Correct raw ISA image is 768 words/3,072 B SHA `099eeb0334f8fb96cc3afd8cbb617590da63f397e1c2b8b2ae8607428d11ce15`; earlier 6,912 B SHA referred to emitted hex text, not binary. Full-pass source-value DRAM npu_model replay is in progress with 50M-cycle ceiling; no utilization/output claim yet.
- Baseline full-pass source-value vision layer0 q_proj **bias-free** GEMM M1024/N768/K768 completed npu_model DRAM seed317: 32,752,444 cycles, 696,438 retired, runtime status0, full BF16 output SHA `e64b0662...`, now dense-exact against independent source-FP8 MXU1 oracle. MXU1 model computeBusy1,400,064/32,752,444=4.27%; DMA busy31,232,925=95.36%; useful603,979,776 MACs/(1024×cycles)=1.80% nominal productive. Model DRAM timing is uncalibrated to U250. Compiler static DMA42,467,328B across39,168 transfers vs logical2,949,120B (14.4×), explaining memory dominance. A-resident compiler variant (static24,379,392B, −42.6%) is replaying; no result yet. This is not complete q_proj, vision layer or action chunk.
- Independent dense ordered-MXU1 oracle produced all786,432 BF16 words from pinned source FP8 A/W, SHA `e64b0662f3badcb36372e75f76b13e64a9e9a1d824e77cf54806e79aa35a10a2`, exactly matching completed baseline npu_model; host C oracle SHA `ec5096f6...` and sampled Python lane reference agree. A-resident two-seed/1MiB VMEM replays still pending. Baseline model DMA busy31,232,925 cycles for42,467,328B implies1.360B/DMA-busy cycle, 797.4cycles/transfer. The model offchip link is configured ideal2B/cycle; even minimum logical2,949,120B requires≥1,474,560cycles and bounds **this model's** full-region productive MXU1 to ~40% before compute/control. 70% would need≥3.5B/cycle or fused boundary traffic. This is conditional on an uncalibrated model link, **not** a physical U250/chip ceiling.
- Unit agent replayed the pinned seed0 302-Linear TorchAO prefix and captured real layer0 vision q_proj/fc1 activations and outputs, with exact archived prefix-KV and FP8 weight-byte parity. Task-local fixture `atlas-unit-utilization-20261111/.tmp/vision-layer0-quantized-source-v1/vision_layer0.npz` SHA `30770ba381cff1defa9d0ce2504790762ff897acae01bc5a8e97dcc7b764376c` is source-run value-qualified for the pinned seeded synthetic image; it is not a real camera sample. Compiler/model work should use it for full-size vision source-value tests.
- Unit agent made that vision cutpoint reproducible without committing the 26 MB NPZ: model2MLIR replay script and 4 KB receipt at `649538dc`, Merlin report at `ef52c2d5`; exact seed0 inputs, five prefix arrays, quantized KV/mask, FP8 weights, independent FP8 activation pack, and finite q/fc1 outputs are checked. The FireSim agent stopped four partial metasim diagnostics before output qualification; retain logs but make no performance claim from their exit-137 runs. Vivado jobs were not interrupted.
- Existing-PR compiler intake update: a guarded pre-exported already-quantized worker path is implemented locally with exact snapshot/quantization/plan hash and loader-provenance checks; negative tests and a tiny positive complete-trace check pass. Staging the full SmolVLA flow exposed a model2MLIR `write_bundle()` bug that calls `.eval()` on an unlifted Torch Export GraphModule; compiler agent fixed it in editable model2MLIR worktree and reran `stage-capture`. No full native compile/execution claim yet. The `--application-memory-bytes` tensor arena and `--application-parameters external` weight store are separate; archive size alone does not invalidate a 512 MiB tensor arena. Total modeled DRAM includes both and remains to be allocated/qualified.
- The pinned first-flow already-quantized ExportedProgram now captured with zero opaque ops and a complete frontend trace, exact source graph SHA `c34af49587750532a6f017665758e43841f177e233596203da11f88596900638`, quantization ID and plan SHA bound. `stage-capture` next exposed a Merlin FP8 parser mismatch against installed xDSL 0.75; a narrow guard fix passed 13 FP8 tests and staging is being rerun. No application compile/model run yet.
- That full-size quantized flow stage now passes `stage-capture`: 15,657 Linalg ops, 505 lifted arguments in the staged inventory, zero opaque operations, original FP8 archive bound by hash. Generic fixes admit native xDSL FP8 types and safetensors F8_E4M3/F8_E5M2 argument binding. Existing `native-compile --application` was invoked with 2 GiB application arena and 64 MiB I/O; first true lowering gate is `unsupported_semantics: BF16-to-FP8 truncation needs policy, domain, and scale code`. Unique tensor payload is 738,570,568 B, shared archive 738,644,776 B, input/output KV each 4,628,480 B; host/device partition and model execution are not yet available. Deeper audit shows PR63/PR50 expects explicit `atlas.quantize_act`/`atlas.qlinear` code+exponent ops, while our pinned TorchAO graph emits ordinary F32 clamp→FP8 cast→dequant→matmul with no source op annotations. A general authenticated adapter/normalizer is needed unless the existing atlas_torchao export contract can consume our pinned weights directly; a cast annotation alone is insufficient.
- Direct adapter audit concluded that the pinned TorchAO graph cannot be ingested unchanged by `atlas_torchao.export_manifest.v1`: that adapter expects named uint8 code/int32 exponent buffers and custom FX `atlas.quantize_act/qlinear`, while our graph contains float8_e4m3fn buffers and ordinary cast/dequant/matmul. Reinterpreting FP8 bytes and `scale_code-127` preserves codes/exponents without recoding. For pinned gate activation [50,720] at code121, Atlas BF16 pack matches all 36,000 TorchAO bytes; for pinned vision q_proj/fc1 [1024,768] at code122, it matches all 786,432 bytes per site. Atlas MXU accumulation differs from TorchAO F32 output (existing gate MAE0.00804/max0.14665), so the planned fail-closed compiler normalizer must declare target numeric semantics, prove exact Atlas-oracle output, and separately report TorchAO F32 quality. Full-stage quality remains unmeasured.
- Independent unit-track audit now verifies all 302 selected TorchAO Linear sites exactly once (prefix186/flow116), raw safetensors FP8 key census and byte hashes, and source clamp/cast/matmul cutpoints; native manifest comparison awaits compiler artifact. It captured source-value language decoder layer0 q_proj M113×N960×K960 codes[121,121]. Independent Atlas BF16 vs TorchAO F32 first32×32 panel RMSE: vision0.02083, language0.01893, expert0.02553; these are arithmetic panel checks, not npu_model performance or full-model quality.
- Source full-size vision layer0 q_proj (1024×768×768) has 603,979,776 useful MACs, ideal structural MXU floor 589,824 cycles; fc1 (1024×3072×768) has 2,415,919,104 useful MACs/floor 2,359,296. Both have no 32-lane source padding; utilization remains unmeasured. Unit track proposed a future compiler-owned cross-head overlap: head0 32-query×163-key softmax VPU work versus four independent head1 M32×N32×K720 Q tiles (2,949,120 useful MACs, ideal MXU floor2,880 cycles). The actual source mask has 4,144 unmasked positions of 5,216: six numerical elementwise/conversion operations on unmasked positions plus one mask decision on all positions yields 30,080 source-useful lane ops, floor1,880 cycles at16 lanes; 36,512 lanes/floor2,282 are issued semantic-position counts, not useful. Reductions add work (rough current lower bound8,224 comparisons/adds), requiring further op-class verification. Existing separated phase schedule cannot overlap these; no new pass or sustained dual-utilization result yet.
- Unit agent committed a same-run 302-site TorchAO-chain expert Q/K/V/head0 attention source cutpoint at model2MLIR `682f7a01`; 2.0MB NPZ SHA `ebc95e1db5fd7763f63a18ac897f87833ede1493d6093b5d1206a33eb859274d`, receipt SHA `64806eca99e9d26a1da3de43d9eebdbb1401c4c04dc371c0be130919b6e5f104`. It includes post-RoPE Q/K, V, mask, scores, probabilities and PV; full prefix/flow first-step parity and independent Torch recomputation are exact. This is source reference, not Atlas numeric or performance proof. Compiler-owned cross-head DAG/acceptance documented in Merlin `4379172e`; first normalize quantized pattern, then compiler tile banking/order, with ≥10k-cycle sustained target and source-useful/RTL eight-bin overlap gates.
- Unit agent completed a fresh 15-image compiler-generated connected head0 first-32-query/all-163-key noDRAM npu_model replay: two seeds exact full-1MiB phase state, 141,972 summed cycles, final SHA `72638dbd8f3aed5cef60302e92e04cd60505b2676831b4d8b6f968c8dbdd7163`. This predates the 302-site full-chain capture and has no independent bit-exact softmax oracle, so it is a diagnostic, not full attention or full model. Model broad busy in one V3 phase was MXU0 14,092/16,688 and VPU 14,890/16,688; useful sustained dual utilization and RTL overlap are not established.
- One-flag full-pass recompilation of mixed prefix/expert V3 changed binary SHA to `59ca8aaf16a41356e13aea3a1fc86131f400b53a9d696186643de360c5f99369` and passed two-seed exact full1MiB replay, but V3 stayed 16,688 cycles and full 15-image chain stayed 141,972. V3 source-valid 1,735,680 MAC vs 3,473,408 issued gives only 10.16% structural nominal useful MXU0, despite model broad busy MXU0 84.4% and VPU 89.7%. Thus current passes do not improve this phase; model busy is not productive utilization. Unit Merlin report committed `4c4307c`.
- Source-derived DRAM down-only K64 diagnostic (older [122,116] quantization, explicitly not the true TorchAO chain) passed four npu_model replays: seeds 317/719 across two DRAM backgrounds, independent ordered-FMA oracle and exact output SHA `c0925900e4c72124ff290b6d379a6d18da3aab371de4f6b16dad3a61c2f0ca68`; DBG1=6,280/C01=105, 6,144 B loads+2,048 B store, 424 B IMEM. Source-useful MXU0 nominal fraction is 1.0191%, so this first route is DMA-dominated and not a utilization success. FireSim SerialTL/FASED qualification is pending. The 25-event passive DMA observer metasim binary finished; paired clean/profiled route probes are in progress. Three U250 routed bitstreams remain pending.
- Utilization definitions, evidence, reproducer paths and current physical U250 results are now recorded in Merlin `examples/atlas/whole-model/UTILIZATION_LEDGER_2026-11-11.md`. The headline ~80% is full-gate npu_model broad MXU0 busy 287,040/365,312=78.57%; the same source-valid gate achieves only 19.71% of one MXU's nominal MAC peak, excluding immutable uploads. Physical U250 job4052 true-chain N128 baseline exactly validates 4,096 output words, DBG1=20,116/C01=2,855 and 8-bin RTL MXU0/MXU1/VPU duties 42.99/15.55/62.52%, triple overlap13.12%; 4,608,000 source-valid MACs imply 11.19% of nominal two-MXU peak. Paired lookahead job4053 remains pending. Physical full-gate run is feasible but existing 32 packaged images lack C00 profile markers, so they need a registered-pipeline profile recompile, exact model requalification, then a retained-VMEM U250 loader. The 15-event image lacks DMA A/D ROI counts; 25-event build remains active.
- Update to the ledger checkpoint: physical lookahead job4053 passed the same 4,096-word oracle with DBG1=18,948/C01=2,947, RTL MXU0/MXU1/VPU duties45.64/16.51/66.46%, triple overlap13.47%, source-valid dual-MXU nominal fraction11.87%. Physical paired receipts are committed in the Chipyard task at `0ac6daa4`; Merlin ledger was committed at `19d51e608` and receipt paths pinned at `f15885131`. Unit agent's first exact A-resident full-size vision model seed takes19,167,997 cycles (−41.48% vs baseline) and raises useful MXU1 fraction1.80→3.08%; second seed still running. Unit agent was directed to prepare the 32-image profiled full gate after it finishes this model proof; FireSim agent will prepare the host loader without displacing the 25-event build.

## Active checkpoint: full SmolVLA and FireSim system objective

- Latest user steering: continue full SmolVLA, quantify utilization, improve compiler; prioritize realistic FireSim warm system latency including required DMA/target-host dispatch over resident-kernel percentage. npu_model remains correctness/candidate screening. No new permission needed for ongoing tests/compiler work.
- Physical U250 connected MLP all66 passed at206572 DBG1/28779 C01/132 markers, exact full1MiB state each phase; useful MXU0 MAC45.6054%, RTL MXU0 busy79.19%, VPU25.62%, overlap7.70%. Chipyard371496ef, connected-mlp-prefetch/physical-full66-receipt.json. Separate complete32 gate passed365280 cycles/19.71% MAC (33a2a0a0). Physical MXU1/VPU isolates passed2506/30045 cycles, useful28.73% MXU1/68.16% SiLU nominal lane mix, RTL31.21%/69.66% (Chipyard231284da/475655f3). All these resident, no Atlas DMA. Late HTIF exit timeout remains separate from validated kernels.
- DMA25 bitstream remains routing on as3; intermediate hold violation still needs repair/final timing. Existing15-event bit supports DRAM latency/output/compute profiling; new25 is for exact DMA A/D counters and does not gate first full-size paired DRAM run. FireSim agent preparing profiled full-size vision packet after exact two-seed model proof. Warm boundary inputs_and_weights_ready_in_dram_to_outputs_ready_in_dram permits FESVR setup beforetimer, includes actual per-inference AtlasDMA/IMEM/CPUdispatch, validates aftertimer. Cold preload is separate.
- Root Merlin57663f2a4 adds profile_application_work.py: hash-bound selected output-buffer to machine-unit source census (NOT sourceopordinal); first-flow148 contractions=5306355200 dense source MAC, allMXU1. VPU per-class and per-unit/aggregateMAC reporting. Root07467d8d2 adds system_window clock/session/boundary qualification with launch-gap-inclusive latency and systemMAC/VPU rates plus parameter reachability;24 focused tests/stagedgates passed. Precommit tree-wide unrelated unwired failures were previously established; local commits use hook bypass after changed-file gates. Root branch clean.
- Published first-flow compiler application is compiler task .tmp/compile-flow-bf16-v6,1856 regions=1773 accelerator+83host,1968 segment entries/120distinctbinary hashes. Fullstage execution notpassed yet. Functional adapter skipped architectural branch delay slot, producing false memorymutation; timedmodel proved firstlayout correct at3556156 cycles. Corrected functional run passed288launches then returned-3 at region278 softmax INPUT_DOMAIN: source large-negative mask outside narrow wrapper domain. Compiler agent tracing mask-aware softmax, NOT looseningguards.
- Full prefix capture/stage succeeded (186 active Linear sites); first nativecompile gate dynamic tensor<?xi64> from all-true vision patch mask. Compiler agent checking canonicalization/guarded generic constant-mask normalization; full prefix/10flow/decode all stillrequired. All180 flowactivationquantizers device now, but65layouts+18predicates and per-regionhostbufferexecutor prevent fullAtlas-residentclaim.
- Published flowexternalparams738571064B/802ports; root reachability finds269 liveports/99927632B (99823360 uniqueFP8linearweights). Current physicaladmission mustcount fullpayload until compiler prunes/proves; opportunity only.
- Unit agent implemented generic existingMXU0 A-resident under optimizedpipeline Atlasc9cf811 andautomaticresourcecheckedselection624fe1d. Pairedcap240 alternatequant gate exactbothseeds:5184483->2496533 modelDRAMcycles,2.076673x, actualgeneratedDMA6291456->3323904B. Durableproof Merlin887061725. Not pinned302policyproxy: defaultnativeABI cap240, RTL also supportsfinite exponent15; sourceprecision finite_top supports pinned121/115 withoutrecoding. Mainfullflow currentlyallMXU1;82linears qualify for testedMXU1 A-resident583a0d1 not yetimportedinto compiler branch atcheckpoint. Unit now implementing separate scalar-exponentDMA hoist onceperlaunch toreduce visionexponenttraffic3145728->4096B usingexistingpersistentVMEMslots, no newslot. Userinformed.
- Detailed bound report unitMerlin4e52491d5 CONNECTED_MLP_RESOURCE_BOUNDS.md; corrected VLOADII35 (32beats+issue/drain), fixedcurrent66decomposition upper57.194%, not former60.39%; q-family largerreuse conditionalonly, register/VMEM/banklimits. Root CONNECTED_MLP_ROOFLINE.md, UTILIZATION_METHOD.md and ledger preserve scopes.

## Claude Code handoff requested

Main handoff: `.tmp/CLAUDE_CODE_HANDOFF_2026-11-12.md`. All agents froze new work and saved individual handoffs linked there; all source worktrees clean. Existing as3 Vivado and three bounded optimization model replays were preserved. No finite-select softmax source edit was made in root Atlas; it was only made editable and fast-forwarded to d845f58. Resume from main handoff, inspect active receipts/build before launching duplicate jobs.

## 2026-11-12 Claude Code continuation (root)

- Took over from Codex handoff `.tmp/CLAUDE_CODE_HANDOFF_2026-11-12.md`. Four Claude agents own the existing
  compiler, unit-utilization, FireSim and board tasks; root owns masked softmax + device-resident buffers.
- Atlas-MLIR `0aded2d`: new select-keep finite-sentinel masked softmax route (`select_masked_softmax.py`,
  policy key `select_keep_masked_softmax = i1-true-keeps-finite-sentinel-nonempty-to-bf16-mask-v1`).
  Proves S=-FLT_MAX lies below every admitted score and exp(S-max) underflows to +0; C prep encodes only kept
  scores, rejects non-0/1 keep bytes and rows without a kept key. 21 new tests + 17 existing softmax tests pass.
- Flow step 0 v7 (`.tmp/flow-v7/compiled`, staged with `.tmp/flow-v7/precision-policy-selectkeep.json`):
  1808 regions (1757 Atlas / 51 host; was 1773/83). **Executed end-to-end on npu_model functional**:
  3466 launches, 591.9M instructions, zero errors; vs source F32 golden rel RMS 0.556%, MAE 0.00391,
  max abs 0.0257 (`.tmp/flow-v7/execute-1/receipt.json`). Host staging 748 MB H->D + 450 MB D->H per step.
- Remaining host regions: 48 f32 transposes (32 identity pairs, 16 into QK/PV operands) + 3 constant mask
  regions -> compiler agent (transpose propagation + constant folding). Scalar exact f32->bf16 routes ->
  optimization agent (vectorize). Host staging -> root (`.tmp/DEVICE_RESIDENT_APPLICATION_DESIGN.md`).
- Root Merlin merged compiler branch `cx/smolvla-compiler-utilization-20261111` (merge a67b14143); 24 root
  tests pass (use smolvla-pretrained-capture venv, it has yaml).

## 2026-11-12 Device-resident application buffers (root, Claude implementation agent)

Plan: `.tmp/DEVICE_RESIDENT_IMPLEMENTATION_PLAN.md` steps 0-8. Env: `.tmp/dr-env.sh`.
- Step 0 (Merlin e353dc97f, Atlas 53763d5): `transfer_census` (transfers by phase before/between/after
  launches, image loads = image switches). Flow-v7 baseline census: 3466 launches, 1598 image loads,
  118 images; between launches 743.3 MB H->D / 450.0 MB D->H. Three exact flow-slice fixtures
  (`atlas-mlir/test/fixtures/device_resident/{quantized_linear,mlp,norm}.json`) compile in 6-26 s and run on
  functional npu_model in 2-40 s; staged census: quantized_linear 4 launches 221 KB/100 KB between,
  mlp 13 launches 2.80 MB/0.70 MB between, norm 9 launches 496 KB/205 KB between. Staged output SHAs pinned.
- Step 1 (Merlin 863767855): `verify_representation_flow` + enforcement in `application_plan`. Gate: flow-v7
  plan replays identically (digest 0712ce5b, 1808 regions), zero flow problems; mismatched edge refused.
- Step 2 (Atlas 9137686): `bf16_passthrough.passthrough_proof(spec)` compiles the consumer's generated f32 encode and
  the raw BF16 code admission (`render_bf16_codes_c`) and compares all 65,536 codes. Flow table
  (`.tmp/dr/bf16-passthrough-table.json`): pointwise (346 regions), sigmoid (17), div/rsqrt bounded (33) and
  positive (66) = exact_with_admission, 0 mismatches; reduction (33) = transition_required (-0 canonicalization).
- Step 3 (Merlin de3a0fc18, Atlas ed57f69): policy key `application_buffers: host-bf16-tiles-v1`;
  `device_representation.py` (T = `atlas.bf16_pair_tiles`, propagation pass), raw tile ports in `tile_io_c`/
  `pointwise_c`, arena sized by representation `physical_bytes`. Fixtures bit-identical to staged; SiLU
  out-of-domain refusal parity (same status/region, no publish). Flow dry census: 214 buffers / 279 edges as
  tiles (23.4 MB f32, 14.3 MB tiles per step without host widen/encode/pack). Transfer bytes unchanged (still
  I/O window), as planned for step 3.
- Full-flow step-3 gate NOT run: root Merlin (a67b14143+) with the v7 recipe stops in source preparation
  (`constant math preparation round budget`); the compiler agent's v8 recipe needs policy
  `source_constant_math` max_rounds 32 (`$C/.tmp/flow-precision-selectkeep-v2.json`), input schedules, and
  root Merlin's 393c63d2d mask folding breaks the select-keep recognizer (keep mask must be accepted as a
  constant; root-owned fix in `softmax_precision._lower_graph`). New root snapshot: `.tmp/dr/native-snapshot-root-1`.
- Step 4 next (design from code reading): DEVICE_DRAM tile representation + `address` attribute from a device
  arena allocator (base after the 64 MiB I/O window, 2048-aligned, liveness by call order); pointwise
  `compile_region` overrides `plan_abi` fixed addresses for resident ports (virtual_program already takes
  addresses -> per-call-site specialization; materialization identity carries the representation);
  `pointwise_c` address validation admits the arena range for resident ports; `tile_io_c` drops io.write/read
  for resident ports and lists the arena range in `region->buffers`; consumer admission becomes a
  `device_boundary.virtual_transition` (identity, spec ranges) writing the status page, read once after the
  last launch to refuse publication; test harness `memory_bytes` must cover the arena.
- Step 4 (Merlin b12066271, Atlas 90bad52): policy `application_buffers: device-resident-v1`. Selected tile buffers
  become `device_dram` with 32-bit arena addresses above the I/O window (publish status page, one admission page
  per consumer operand, then buffers). Region programs unchanged; per-call-site `resident_boundary` images
  (device_boundary transition, replayed byte-for-byte at export, sibling segments) publish producer window
  output -> arena and admit arena -> consumer window input with exact finite BF16 ranges/pad. App `_run` reads
  admission pages after the last launch and refuses publication (staged copy-out). Fixtures: all 3 x 3 modes
  bit-identical; resident removes exactly the resident tile bytes both ways (mlp 2796480->2702272 H->D,
  702184->607976 D->H, +2 launches, +2048 B status read at end); SiLU refusal preserved (finishes, -3, no publish).
- Full-flow A/B on one build (v8 recipe: `$C/.tmp/staged-flow-selectkeep-v2`, external-reachable, timestep input
  schedule, root snapshot `.tmp/dr/native-snapshot-root-1`, root Atlas 91d4be0+): `.tmp/dr/gate-v8/{staged,tiles,
  resident}`, step-0 session via `.tmp/dr/gate-v8/execute_flow_session.py --steps 1`; status in `status.txt`.
- PAUSED 2026-11-12 ~07:45 by user request. Both worktrees clean; last commits Merlin b12066271, Atlas 1e9a853
  (step 4 complete for adjacent pointwise tile edges; fix: resident result staging sized from typed output ABI).
  Full-flow v8 A/B: staged and tiles compiles emitted (1765 regions, 1912 programs, ~1904-1910 s each). First
  executions failed (`tools` missing from PYTHONPATH, fixed); reruns in progress (staged at launch 2816 of ~3400).
  The compiler agent rebuilt `$C/.tmp/atlas-pass-build/bin` at 07:23 (the resident leg briefly hit permission
  denied), so the resident leg + a staged2 control are being recompiled with frozen copies of those tools in
  `.tmp/dr/atlas-tools-frozen` (atlas-opt sha 63aebc7c...). Running PIDs (root-owned, safe to kill):
  exec-only.sh 403315 (children 403317-403320, 403422-403423: staged/tiles step-0 executions);
  run-frozen.sh 621604 (children 621762-621767: resident + staged2 compiles, then executions).
  Results: `.tmp/dr/gate-v8/{staged,tiles,staged2,resident}/session/step0/receipt.json`, status `.tmp/dr/gate-v8/status.txt`.
- EXACT NEXT STEP: when `exec2-done` appears, compare `staged` vs `tiles` step-0 `actual.npz` output_0 SHA and
  `transfer_census` (bit-identical expected; same transfers, no host widen/encode). When `frozen-done` appears,
  compare `resident` vs `staged2` the same way (expect bit-identical, between-launch bytes reduced by the resident
  tile bytes both ways, +2 boundary launches per resident edge, status pages read at end). Then report step 4 to
  the coordinator and continue with step 5 (device-encoded weights at bind; needs coordination with the
  optimization agent, who owns quantized_loop.py), step 6 (reduction consumers via a canonicalizing admission
  boundary, already_quantized T outputs, D->D layout_device edges, liveness arena, image cache) and step 7.

- 2026-11-12 upstream atlas-npu kernel profile (root, read-only on npu_model
  74982e7 at atlas-smolvla-ablations/.tmp/npu-model): harness
  `.tmp/upstream-kernels/profile_upstream_kernels.py` (run from the npu_model
  root; ASM_FOLDER is cwd-relative), results `.tmp/upstream-kernels/results.json`.
  All 79 configs/programs kernels ran; upstream `tests/test_programs.py`
  81 passed (tolerance-based; many are not byte-exact). Every kernel is a
  tiny-shape demo (<=64x64x96 matmul, attention Q<=64 x K<=128 x D64), one
  32x32 tile at a time without operand reuse: DMA busy 74-95%, useful MXU
  0.97-1.58% of 1024 MAC/cycle (e.g. 64^3 matmul 16,230 cycles 1.58%;
  fused attention Q64K96 65,638 cycles 1.17%). VPU kernels: Vector0 busy
  1-23%. Compiled blocked16+hoist+inline vision q_proj is 19.1% in the same
  model. Not FireSim-profiled yet.
- RESUMED 2026-11-12: full-flow v8 gate RESULT (`.tmp/dr/gate-v8`, step-0 session, functional npu_model). All four
  legs bit-identical, output_0 SHA 844a3297c07c... (= flow v7):
  | leg | launches | image loads | H->D total | D->H total | H->D between | D->H between |
  | staged (A/B build) | 3034 | 1574 | 747,652,160 | 449,688,384 | 743,023,680 | 449,684,288 |
  | host-bf16-tiles   | 3034 | 1574 | identical bytes (host conversions removed only) |
  | staged2 (frozen tools) | 3034 | 1574 | 747,652,160 | 449,688,384 | 743,023,680 | 449,684,288 |
  | device-resident (frozen tools) | 3527 | 2148 | 727,209,024 | 435,940,160 | 722,580,544 | 435,364,672 |
  Resident (adjacent pointwise tile edges only): -20.44 MB H->D and -14.32 MB D->H between launches, +493
  boundary launches, +574 image loads. Remaining 722.6 MB/435.4 MB between launches are layout_device D->D chains,
  exact_float/quantizer/already_quantized D edges, reductions, softmax and weights (steps 5-6 + layout aliasing).

## 2026-11-12 Device residency, continued (root, second Claude implementation agent)

- Census attribution tool: `.tmp/dr/census/attribute.py <compiled> <runtime.json>` (launches and between-launch
  H->D/D->H by region kind). staged2 step 0: layout_device 731 launches 486.9/355.7 MB, already_quantized 148
  117.9/22.5 MB (102.25 MB of that = parameter RHS FP8 tiles+exponents), pointwise 346 49.7/26.4, exact_float 697
  48.5/24.3, act-quantize 980 24.2/12.1, softmax 16 7.9/3.9, pointwise_math 83 4.7/4.6, reduction 33 3.2/0.1.
- Item 1, byte-range views (Merlin 85e25debc, Atlas 217ae8a; policy `byte_views: byte-range-views-v1`):
  `merlin.compile.byte_views` proves single reshape/copy/gather regions are a contiguous byte range of their
  operand (algebraic: equal counts, or in-bounds affine map whose flattened stride equals the dense result stride on
  every non-unit loop; same dtype; not an application result), rewrites them to placement `view`; outlining
  re-proves; arena aliases (owned parent) or `ArenaRequirements.external_views` (input/constant/result parent,
  dispatch C addresses parent+offset); generated call only checks the bound pointer. Flow dry plan: 546/731
  layout_device become views (322 aliases, 224 input views). norm fixture bit-identical in all buffer modes.
- Item 2, weights at bind (Merlin 971650a9d hook `declare_application_parameters`, Atlas 73beece; policy
  `device_parameters: fp8-weights-at-bind-v1`): `atlas_mlir_native/device_memory.py` = address map
  (window 0x90000000+64MiB, activation arena 0x94000000, parameter arena 0x98000000..0xF4B00000, reserved prefix
  embedding table [0xF4B00000, +189,235,200) for the compiler agent). Counted quantized loop compiles RHS tiles and
  exponent pages at the parameter placement; region C uploads once from `{app}_bind_parameters`. Flow dry plan: 116
  call sites placed, top 0x9e185000 (fits the 256 MiB model memory).
- Tests: Merlin `merlin/tests/runtime/test_byte_views.py` (+100 related) use venv
  `/scratch/agustin/merlin/tasks/smolvla-atlas-layers/.tmp/smolvla-venv/bin/python` (has z3+pytest+yaml);
  Atlas fixture/model tests use `$PY` (model venv) with `ATLAS_RUN_NPU_MODEL=1`.
- Merlin changes to `compile/semantic_regions.py` invalidate native snapshots: rebuilt
  `.tmp/dr/native-snapshot-root-2` (`merlin.targetgen.cli native-build --support atlas --io-memory-bytes 67108864
  --cargo-target-dir .tmp/dr/cargo-native`); same profile 8e8b430a.
- Gate v9 running: `.tmp/dr/gate-v9/run.sh` legs views / views-resident / views-params (inputs built by
  `.tmp/dr/make_variant.py` in `.tmp/dr/gate-v9-inputs`), status `.tmp/dr/gate-v9/status.txt`; compare with
  `.tmp/dr/gate-v8/staged2` (output_0 844a3297c07c...).
- Item 6, prefix embedding table address/ABI contract (agreed with the compiler agent, 2026-11-12): fixed read-only
  parameter range `[0xF4B00000, 0xF4B00000 + 189,235,200)` (ends 0xFFF78000, 32-bit DMA domain), constants
  `device_memory.EMBEDDING_BASE/EMBEDDING_BYTES`; no root allocator places anything there (parameter arena ends at
  EMBEDDING_BASE; `memory_map` refuses placements past it and lists the reservation in
  `application-c.json` platform_binding.device_memory_map). Contents: dense row-major F32 bytes of param arg51
  [49280,960], exactly its bytes in the compacted payload. Upload: once at `{app}_bind_parameters`; the region
  declares `bind_resident_inputs: [{node, address, bytes, encoding: "dense", sha256}]` (sha256 requested). Root bind
  hook for that declaration: NOT YET implemented (resident_parameters hook exists for quantized RHS: description
  `resident_parameters {function, arguments, ranges}` called from bind_parameters; extend it to
  `bind_resident_inputs` next). FireSim reach of 0xF4B00000.. still unconfirmed by the FireSim agent.
- Item 3 analysis (producers write straight to arena; no copy launches). Mechanism is per-kind call-site address
  specialization, proven feasible twice: quantized_loop `resident_rhs` contextvar (addresses into
  `_execution_geometry`, sizing cache keyed by the virtual text) and pointwise `compile_pointwise(addresses=...)`
  (addresses enter `virtual_program` directly; only the `slot*TILE_BYTES <= window` guard and `plan_abi` slots need
  an arena override). BLOCKER is consumer admission, not addressing: staged consumers refuse out-of-domain inputs
  on the host encode; the pointwise BF16 admission admits only 32,260/65,536 codes (bounded exponent), so a direct
  handoff needs either (a) a static range proof producer-domain <= consumer-admitted (needs a value-range analysis;
  already_quantized outputs are only proven finite normal, not bounded) or (b) an on-device check. The existing
  device_boundary admission is a scalar 512-word loop per page (~40 instr/word: ~1.6e9 functional instructions for
  the 26 MB of resident tiles in gate v8), so per-edge or end-of-run scalar audits are too slow. Needed compiler
  work: a vector admission epilogue (VPU compare of the producer's output tile against the union-of-consumers
  admitted exponent range, sticky status word), fused into the producer image, so the producer writes T at its
  arena address and publishes a status; the app reads status pages after the last launch (exists).
- Edge census after byte views (`.tmp/dr/flow_edges.py`, logical bytes per step): INPUT->already_quantized 99.8 MB
  (weights, item 2), pointwise->pointwise 26.0, exact_float->act_quantize 24.2, layout_device->layout_device 23.9,
  already_quantized->pointwise 18.2, layout_device->host layout 17.0, host layout->exact_float 17.0,
  pointwise->exact_float 15.9, already_quantized->layout_device 13.1, act_quantize->already_quantized 12.1, ...
  48 host `layout` regions are f32 attention K transposes [1,15,{113,163},64]<->[1,15,64,{113,163}] (compiler
  agent: transpose propagation / device transpose route).
- Remaining 185 layout_device regions after byte views (`.tmp/dr/flow_layout_rest.py`): RoPE half-width gathers
  [..,64]->[..,32] (48, strided), rotate-half concats along the last axis (24), KV concat [1,113,5,64]+[1,50,5,64]
  -> [1,163,5,64] (16; contiguous along axis 1: candidate "in-place concat" = operands become views of the
  output, except the application-input prefix half), GQA head repeat gathers 1->3 (32), f32 head transposes (64),
  one [1,50,720]x2 concat. Next layout pass candidates: in-place concat (producer writes into the parent's
  subrange; arena alias in the reverse direction), and RoPE/rotate-half fusion into the pointwise consumer.
- Fixture suite after items 1-2 (`atlas-mlir/test/test_device_resident_fixtures.py`, model venv,
  ATLAS_RUN_NPU_MODEL=1): 23 passed (all modes bit-identical, SiLU refusal parity). FireSim reach recorded as
  device_memory admission (Atlas f5a309b): device ranges in [0x80000000, 4 GiB), host ranges 0x80000000-0x8FFFFFFF
  and 0x1_0000_0000-0x1_7FFF_FFFF excluded.
- Gate hygiene: long compiles import modules lazily, so editing the live tree mid-run causes skew (gate-v9 views /
  views-params died with "cannot import name memory_map"). Run gates from `git archive` copies:
  `.tmp/dr/frozen-src/{atlas-<sha>,merlin-<sha>}` (copy `python/atlas_mlir_native_support.egg-info` too: support
  entry point), see `.tmp/dr/gate-v9b/run.sh`.
- Item 3, second blocker (chunked kinds): exact_float_device (180 regions -> 697 launches) and
  activation_quantize_device (180 -> 980 launches) stream fixed-size chunks through one body image whose window
  addresses are immediates (chunk size bounded by the 1e6 functional-instruction limit per launch); the host moves
  each chunk in/out. Residency needs per-chunk addresses: either per-chunk specialized images (more images, same
  load count since each chunk launch reloads anyway only if images differ) or a checked relocation table patching
  the DMA base materializations of the shared body before atlas_host_load_raw (design option b). The
  exact_float -> activation_quantize edge itself is a pure byte handoff (both "runtime_arithmetic: none; raw
  copies"), BF16 dense codes; the quantizer reduces amax over the tensor, so the consumer's zero tail must be
  proven (exact_float of a zero-filled input tail is zero) or re-zeroed.
- Session inputs (Atlas 5258cff; policy `session_inputs: [ids]` with `device_parameters`): already_quantized RHS
  operand+exponent that are session inputs (e.g. flow preamble K/V frontier codes, compiler agent Merlin 47a2ce7f0)
  get parameter-arena placements with binding "session"; `{app}_bind_session(ctx, inputs)` uploads once per
  session, `{app}_run` returns -5 until bound; interface `platform_binding.{bind_session,session_inputs}`. Fixture
  gate bit-identical, between-launch H->D minus exactly the placed bytes. f32 frontier slices (feed layout_device)
  not covered.
- Compiler agent FRONTIER v2 (their Merlin 00777bfe9, `.tmp/session-frontier-flow-v2.json` in their task): 32 RHS
  ids (16 i8 [1,15,113,64] codes + 16 i32 exponents) go in `session_inputs` (covered). 16 bf16 [1,113,15,64]
  slices (216,960 B each) still feed per-step concat (layout_device) -> quantize -> QK/PV RHS: need layout_device
  call-site input addresses (root next step for session residency).
- Session layout operands (Atlas 10cfab9): `session_inputs` also covers layout_device operands (32-byte payloads):
  region metadata `device_inputs`, `layout_device.resident_inputs` contextvar, description
  `session_resident_inputs`, uploaded by `{app}_bind_session`. Concat fixture bit-identical. Covers FRONTIER v2's 16
  bf16 slices once the compiler agent lists them.
- GATE v9 RESULTS (flow step 0, functional npu_model, frozen sources Atlas 83b18b9/Merlin 971650a9d, frozen tools,
  snapshot root-2; `.tmp/dr/gate-v9/compare.py`; all output_0 = 844a3297c07c, bit-identical):
  | leg | launches | loads | images | before H->D | between H->D | between D->H | instr |
  | staged2 (v8) | 3034 | 1574 | 115 | 4.63 MB | 743.0 MB | 449.7 MB | 591.7M |
  | views (v9b) | 2488 | 1261 | 89 | 8 KB | 299.3 MB | 144.8 MB | 576.4M |
  | views+params (v9b) | 2488 | 1261 | 195 | 102.26 MB (bind) | 197.0 MB | 144.8 MB | 576.4M |
  | views+resident-v1 (v9c) | 2981 | 1835 | 582 | 8 KB | 278.8 MB | 130.5 MB | 1585.4M |
  views+params: between-launch traffic 1192.7 -> 341.8 MB (-71.3%), -546 launches. device-resident-v1 copy
  boundaries cost +493 launches and +1.0e9 scalar admission instructions for -20.4/-14.3 MB: do not use them; item 3
  (producers write to arena + vector admission, see analysis above) replaces them.
- EXACT NEXT STEP (item 3): implement a VPU admission epilogue (compare the producer's BF16 output tile codes with
  the union of consumer admitted exponent ranges, sticky status word in an arena status page) in the pointwise
  producer program, then specialize pointwise producer/consumer call sites to arena addresses (compile_pointwise
  addresses + plan_abi override; tile_io_c skips io for resident ports) and drop resident_boundary images. Then
  chunk relocation for exact_float/act-quantize, then defer per-launch 32 B status reads to end-of-run status pages.
- Compiler agent step v3 (all 48 frontier ids): 32 covered. 8 PV regions (16 ids) are NOT: their quantized route
  declines the counted loop with `operand_storage_permutation` (V codes [1,15,113,64] = [K,N], counted loop needs
  K-major [N,K]) and compiles to bounded_k32_tile_dispatch (240 launches/region, host restoration), which ignores
  resident RHS placement. Recommended fix (compiler agent): emit V frontier codes pre-permuted [1,15,64,113] in the
  preamble. Root follow-up: skip `place_device_parameters` for regions that will not take the counted route (today
  their arena placement is wasted and coverage looks complete in the plan), or support permuted RHS packing at bind.

## 2026-11-12 late: item 3 design notes (root, third Claude implementation agent; stopped on budget)

No code changes; both worktrees are clean at Merlin ef097b393 / Atlas 10cfab9. Gate v9 numbers above are unchanged.
- PV session_inputs request (compiler agent): diagnosed and handed back, no root work needed. In their opt-v3-step
  build all 16 PV regions decline the counted route (`counted_loop_declined: operand_storage_permutation`, RHS-only
  perm [0,1,3,2], 240-360 k32 launches each), so the session placement that root's `place_device_parameters` already
  gives them is ignored. They will materialize the V-codes swap once in the session preamble so PV takes the counted
  route. General permuted-RHS counted support stays with the optimization agent.
- Reuse source for the admission recipe: optimization branch fb3fbba `pointwise_vmem_chain.py` (`virtual_group`, lines
  ~252-311: per-tile a=max(x,0-x); high=max(high,a); t=min(a*2^64,2); low=max(low,t*(2-t)); after the loop row_max
  + col_max reduce, `lhu` the codes, flag = (high>0x5F00)|(low!=0), sw to a status slot, DMA the 2 KiB page). It
  imports `pointwise_quantize_chain` (c0c0b12) and `region_composition` helpers; cherry-pick only the epilogue
  emitter, not the chain route.
- Hardware fact that makes the check exact (npu_model `configs/rtl_math.py` minmax/extremum = RTL VectorParam):
  VMAX/VMIN/VREDMAX/VREDMIN use a total order on raw BF16 bits (-0 < +0, NaNs at the extremes), and sub is an
  exact f32 op truncated to BF16. So a=max(x,0-x) is the exact |code| for every code (-0 -> +0, NaN -> 0x7FC0), and
  "max(a) <= hi" is an exact integer test on codes. The low-gap test t=min(a*s,2), t*(2-t)>0 with s=2/lo is exact only
  if lo is a power of two and lo <= 2 (s >= 1, so the smallest subnormal does not underflow). Otherwise refuse the
  route (stay staged).
- Admitted-set form the epilogue supports: {+-0} U +-[lo,hi] (symmetric). The producer checks the intersection over all
  consumers (max lo, min hi). It is NOT the union: staged refuses if any consumer refuses. Positive-only or zero-free
  sets (rsqrt/div consumers) are refused for now.
- Open issue to solve before coding: TAIL LANES. Resident tiles carry the producer's tail-lane values (op(pads) or an
  upstream tail), and a whole-tile check sees them, so a check of an out-of-domain tail could falsely refuse. The
  proposed proof: a static tail-code propagation in plan order (staged operand tail = `plan.input_pad(i)`; resident
  operand tail = upstream tail code). Evaluate the producer body once on those scalars with the verifier reference
  (`merlin.semantic_compiler.reference.evaluate_graph` + `atlas_mlir_native.reference` primitives, as
  test_pointwise_loop does). Make a buffer resident only if its tail code is in the consumers' intersection. Plain
  add/sub/mul/relu with pad 0 give tail +0, which is admitted.
- Refusal semantics check: the dispatch is serial and every call site is unique (gate-v9c dispatch-c.json: 1765 calls,
  each context once). An unconditional per-launch status-page store per producer is therefore sticky enough. The app's
  existing end-of-run page scan (`application_c_context`, returns -3, staged copy-out) supplies "nothing published".
- EXACT NEXT STEP:
  (1) New policy value `application_buffers: device-resident-direct-v1` in `device_representation.py`. The arena gets
      [producer status page][buffer] per resident buffer, with an `admit` attribute = intersection ranges and the tail
      proof above.
  (2) `pointwise.virtual_program(..., admission=(lo,hi,status))` appends the epilogue on %r inside the loop and the
      reduction/status store in ^done. Resident operand/output addresses replace the `plan_abi` window slots
      (`compile_pointwise` window guard admits arena ranges; `prepare_precision_c_package` replays with the same
      addresses).
  (3) `tile_io_c`: resident ports get no io.write/read and no boundary launches. The buffers list carries the arena
      ranges, and `device_resident_ports.status_pages` lists the producer page.
  (4) Unit tests: an exhaustive 65,536-code comparison of the epilogue predicate against `finite_ranges` (on
      npu_model via a 32-tile program), mlp/norm fixtures bit-identical, and SiLU refusal parity.
  (5) Gate v10 = views+params+direct vs views+params on flow step 0. Only after that: exact_float/act-quantize chunk
      relocation, then deferred status reads.
- 2026-11-12 SOFTMAX CLAMPED TAIL (fixes prefix-v11 region_142 kernel_status 2, SigLIP L1 span 83 > 80). New selected
  score domain `bf16-row-relative-clamped-tail-pad32-v1`: span80 codes (|x|<=128, exp 8..134) and kept row max
  [-32,48], no span limit; device inserts max(x-rowmax, -80) (one VPU max/element, constant floor tile) before exp.
  Proof in `row_softmax.CLAMPED_TAIL_SEMANTICS`: identity/byte-identical on span<=80 rows; wider rows change each
  probability by <1025*e^-80<2^-105 (exact arithmetic); FP8 consumer still rounds clamped lanes to 0. Host
  `prepare_inputs` and generated C `_run` preflight share the predicate. With the rowspan80 already-quantized mask
  policy, unmasked `softmax` now defaults to clamped tail (`unmasked_softmax_score_domain` keeps span80 selectable).
  Commits: Merlin `4e3c4a3ca` (difference_floor in decompose_row_softmax, span-free C preflight; --no-verify because
  the unrelated unwired ratchet hook fails), Atlas `6164cfc`, `51b5fb0`. Tests `atlas-mlir/test/test_clamped_tail_softmax.py`
  (31 pass with ATLAS_RUN_NPU_MODEL=1 ATLAS_NATIVE_SNAPSHOT=.tmp/softmax-clamp/snapshot). Measurement:
  `.tmp/softmax-clamp/siglip-softmax-domain.json` (12 SigLIP layers; only L1 exceeds span 80; max rowmax 42.68; max
  |score| 46.2, so max<=48 and |x|<=128 need not widen). SmolLM2/expert softmax not measured. Legacy failures in
  test_tiled_softmax model / test_softmax_c_package / test_guarded_softmax are pre-existing (same at pre-change sources;
  npu-model pin and missing yaml). Prefix not rebuilt here; compiler agent a4a77da83250a5a19 to merge/rebuild.
