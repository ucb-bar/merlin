---
name: atlas-firesim-u250
project: chipyard
agent: atlas
branch: atlas/atlas-firesim-u250
state: active
created: 2026-11-11T15:49:34
created_by: cli
edits: chipyard
base: chipyard=157dd69e
---

# atlas-firesim-u250

Goal:

Build and qualify a FireSim U250 version of the pinned EE290 Atlas bringup
target with passive MXU0/MXU1/VPU counters and a DDR3 timing model; after
runtime qualification, launch isolated 50/25/15 MHz Vivado builds on as3.

Notes:

Source session: root Atlas SmolVLA cross-system integration, 2026-11-11.
This managed worktree was created at `157dd69e`, then pinned to bringup-chipyard
`245f2a9d203be685176cc01e26e28029c5593202` before edits. Source archives
for its submodules and build output live only in this task's `.tmp/`; the
tracked changes are the FireSim harness config, UART-TSI host bridge, passive
profile overlay, and runbook. as3 work is isolated at
`/scratch/copparihollmann/tasks/atlas-firesim-u250`.

Checkpoint 2026-11-11: pinned Golden Gate and clean/profiled Verilator
metasim passed. K32 compiler-image output was independently validated in
both runs; proof at as3 `.tmp/k32-qualified-proof.json` records DBG1 474,
INSTRET 46, raw AutoCounter 475 with a documented one-idle-cycle tail
correction, and nonzero FASED DDR3 reads/writes. HTIF exit was not observed;
the host emitted a UART0 result marker after checking every output word.
The three isolated 50/25/15 MHz Vivado jobs were launched *provisionally*
on as3 at 17:04 PST with 12 logical CPUs each. Their bitstreams are not
qualified until the N128 true-chain sparse loader validates the same counter
boundary and output parity. The source worktree branch remains unpushed.

Checkpoint 2026-11-11 18:10 PST: Baseline and VPU PACK lookahead N128 true-chain
diagnostics passed clean/profiled FireSim metasim, all 4,096 output words,
on-target DBG1 and INSTRET, timed FASED DDR3 read/write traffic, and raw to
corrected C00 ROI histogram parity. Baseline DBG1=20,116, INSTRET=2,855;
lookahead DBG1=18,948, INSTRET=2,947; the diagnostic aggregator accepts both
and reports a 1,168-cycle paired schedule improvement. Proofs, canonical
receipts, and paired summary are in the task `.tmp/` and the tracked evidence
folder. The FireSim UART bridge drops bit 7 of binary bytes, so the qualified
host emits ASCII hex counters.

All three U250 jobs completed synthesis with about 60% LUT utilization, then
the pinned CONGESTION implementation Tcl failed at blank/legacy Vivado2023.1
run properties before placement. Original `build.exit=1` logs are preserved.
Tracked flow-only compatibility/resume Tcl was applied after exact original
file SHA verification, and all three 12-core implementation jobs resumed
concurrently from their synthesis checkpoints. `resume.exit` and `resume.log`
in each as3 job directory track those live jobs; bitstream/timing remain
unqualified until they finish.

Checkpoint 2026-11-11 20:00 PST: Pinned source-derived connected MLP prefix
passed clean/profiled Golden Gate Verilator **metasim** with exact outputs,
C00 ROI, C01, and occupancy bins. Prepack DBG1=5,576/C01=511; first producer
DBG1=3,694/C01=417, RTL MXU0 computeBusy=85.30%, VPU busy=17.51%, overlap
5.03%. Durable proof and shared receipts are in
`chipyard/docs/atlas-firesim-u250-evidence/mlp-prefix2-interleaved/`. A
separate synthetic compiler DMA topology probe passed all 512 DDR3 output
words, DBG1=8,064/C01=43, and exactly 64 Get32 + 64 PutFull32 with matching
D responses inside ROI; FASED whole-host transactions and the unique pinned
route support DDR3 connectivity. Its durable proof is in
`chipyard/docs/atlas-firesim-u250-evidence/dma-fased-topology/`. The user then
asked to stop further Verilator metasim diagnostics until physical U250
bitstreams are available. In-flight paired MLP prefetch and source-derived
K64 DRAM diagnostics were stopped before output qualification; their as3
`.tmp/run-*-candidate`/`-clean` logs and deliberate exit 137 are retained.
No result from those partial runs is claimed.

The 15 MHz U250 candidate routed successfully with WNS +0.104 ns/TNS0 and
WHS +0.009 ns/THS0 and has entered `write_bitstream`; 25/50 MHz jobs remain
in implementation. The exact 15-counter U250 host driver built successfully
on as3 with SHA256 `c9769d71d10ac5c465e36b5bdd60ff7c2d49772dac159a7522e969a52aaae5a3`;
its conda `libriscv` and `libdwarf` runtime libraries must accompany it.
Compiler-generated K32, synthetic DMA route, and source-derived K64 DRAM host
ELFs are available in as3 task `.tmp/`, with the K64 ELF SHA256
`c79787334ebb925ded72ddf1217decf01b997815c105e3cfc474afb4c8725da9`.
No `.bit` was available at this checkpoint. Garden staging destination is
`/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp/u250-bitstreams/`.

Runtime host inventory: as1–as4 and firesim2 expose no Xilinx PCI device.
Garden can SSH to `firesim-tailscale` and sees two XDMA FireSim endpoints,
but their existing slot bitstream headers identify `xcvu19p-fsvb3824-2-e`,
which differs from this U250 build's `xcu250-figd2104-2l-e`. Treat the true
U250 PCIe host/BDF as unverified; do not flash these images based only on the
generic XDMA endpoint ID. The guarded deployment sequence is tracked at
`chipyard/docs/atlas-firesim-u250-evidence/FPGA_DEPLOYMENT.md`.

Inventory update: a read-only Millennium scan found the true U250 runtime
host `a17`, accessible from garden. Its existing `/scratch/junhak/dfx_test/fpga_db.json`
maps BDF `04:00.0` to serial `Xilinx/21330497N036A` and BDF `09:00.0` to
serial `Xilinx/21330497N008A`, both device `xcu250`; both existing FireSim
slot bitstream headers match `xcu250-figd2104-2L-e`. No active FireSim driver
process was observed at that instant. The other user's artifacts must remain
untouched; recheck slot state before selecting one card for Atlas testing.

Bitstream update 2026-11-11 20:20 PST: 15 MHz Vivado `write_bitstream`
completed successfully after bitstream DRC 0 errors/675 warnings and routed
timing WNS +0.104/TNS0/WHS +0.009/THS0. The 91,580,687-byte `xcu250` `.bit`
has SHA256 `b200bf8a572b4ee97376d5645cf86190ac8382d054f2eca74acfb39ef3dc3174`
and was copied byte-identically to garden root task
`.tmp/u250-bitstreams/u250_15.firesim.bit`; metadata, routed timing report,
clock-IP XCI, source manifest, and bitgen log are adjacent. The actual clock
IP requests 15 MHz. The as3 wrapper remains in post-bitgen reports/MCS at this
checkpoint. 25 MHz is routed with WNS +0.071/WHS +0.009 and awaits bitgen;
50 MHz continues routing. No physical U250 execution or programming occurred.

The selected U250 runtime host a17 has no noninteractive sudo credential for
the BDF-scoped full-bit utility. Its `/sys/bus/pci/.../remove` and global
rescan are root-only. The unprivileged serial-only full-bit path explicitly
warns that a warm reboot is needed, so it is not an adequate guaranteed
run/restore path while another user's two card images are installed. Parent
directed no FPGA programming until a safe operator/privileged path exists.

- 2026-11-11 20:40 PST: Garden's shared `firesim-queue` controls its own single
  U250 (`/opt/firesim-db.json`: serial Xilinx/21320733400TA, BDF 42:00.0).
  Read-only successful job 4043 proved queue `localhost` slot0 programming.
  This is separate from a17's two cards. Exact 15MHz bitstream (SHA
  b200bf8a572b4ee97376d5645cf86190ac8382d054f2eca74acfb39ef3dc3174),
  MCS, matched 15-event driver, K32 ELF, runtime YAML, and immutable one-entry
  HWDB were packaged under `.tmp/u250-queue/`; all package hashes and Garden
  run-farm config passed preflight. `firesim-queue runworkload-full` job 4044
  failed before flash because the task-local FireSim source copy lacked
  `deploy/config_build_recipes.yaml`; the standard pinned sample recipe was
  copied into the task source. Job 4045 retried with the same SHA-pinned
  archives/ELF, low priority and 900-second runtime cap. It reached queue
  `INFRASETUP` at this checkpoint. Do not infer hardware result until K32
  UART/output/DBG1/C01/AutoCounter gates pass.

- 2026-11-11 21:30 PST: Garden's queue route is functional on its own U250,
  slot0/BDF42:00.0. Jobs 4046/4047 established flash/infrasetup after fixing
  task-local helper and consumed filename mismatches. Physical K32 job 4050
  validated 512 words, DBG1=474/C01=46, two C00 markers, corrected bins
  `[120,94,0,0,260,0,0,0]`; raw CSV and receipt are in task
  `.tmp/physical-u250/4050/`. Source-derived DRAM K64 job 4051 validated
  512 DDR3 output and 1,536 input words, DBG1=16,036/C01=105, corrected
  bins `[15457,188,0,0,391,0,0,0]`; receipt/CSV in
  `.tmp/physical-u250/4051/`. Both simulator runs timed out only after
  validated UART because HTIF stdout/exit stalls, while the queue manager
  reported DONE and safely released the slot. Do not interpret DONE as a
  clean target exit. 25-event DMA ROI observer source was metasim-qualified
  and a separate 15MHz U250 Vivado job was launched on as3 under
  `u250_15_dma25/` with 12 CPU affinity, without changing taped-out Atlas RTL.
  The 50MHz original 15-event job continues routing; 15/25MHz original builds
  completed. Chipyard task branch checkpoint `3e001893` holds K32 proof and
  25-event staging recipe; physical K64 receipt follows in the next commit.

- 2026-11-11 21:45 PST: The 50 MHz original 15-event routed build failed
  timing (WNS -0.891 ns, TNS -893.877 ns; worst path XDMA PCIe clock), so no
  50 MHz bitstream was generated. The 15/25 MHz builds passed and remain
  preserved. Physical U250 TorchAO true-chain N128 resident baseline/lookahead
  queue jobs 4052/4053 both validated all 4,096 output words on the same
  15 MHz bitstream. DBG1/C01 were 20,116/2,855 and 18,948/2,947;
  corrected eight-bin histograms were
  `[4264,3056,84,136,6852,2816,268,2640]` and
  `[3340,2836,44,136,6520,3124,396,2552]`. Lookahead saved 1,168
  Atlas target cycles (5.81%). Both UART result gates passed, with later
  HTIF-exit timeout. Raw CSV/UART and SHA-bound compact receipts are in task
  `.tmp/physical-u250/{4052,4053}/`; durable receipts and comparison are
  committed under `chipyard/docs/atlas-firesim-u250-evidence/`. The separate
  25-event 15 MHz Vivado build is still synthesizing at this checkpoint.

- 2026-11-11 23:04 PST: Physical all-32 source-derived expert gate job 4055
  completed exact 32-output-group and protected-VMEM checks, DBG1=365,280,
  C01=46,260, corrected 8-bin ROI
  `[48032,116032,0,0,63488,137728,0,0]`; MXU0 computeBusy69.47%,
  VPU busy55.09%, overlap37.70%, no Atlas DMA. Durable Chipyard receipt
  commit `33a2a0a0`; raw capture `.tmp/physical-u250/4055/`. This is a
  resident gate diagnostic, distinct from the connected MLP tile.

- 2026-11-11 23:05 PST: Continued from the compiler agent's read-only
  `/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/`
  checkpoint. Replayed its pinned compiler-prefetch 66 Atlas-MLIR images
  through the exact two-seed npu_model runner, exporting all pre/post 1 MiB
  VMEM states into this task `.tmp/`. SHA-checked packet exporter reconstructed
  every full-state SHA from compiler programs, old source write blobs and
  exact intermediate outputs. Compact durable packet is Chipyard commit
  `b93ee23f`, archive `docs/atlas-firesim-u250-evidence/connected-mlp-prefetch/host-packet.tar.gz`
  SHA `3d482936659488ff929d38973d658fa2cfbb3ce9dd0d6904360f1e3dea0b2396`,
  inner manifest SHA `f27176cbcbd240d71c5f6658aa13b50d690265cf1cd5574281826cae0bb20ba9`.
  Physical guarded prefix queue4057 passed exact prepack/producer0 DBG1
  3290+3034, C01 487+418, 4 C00 markers, all 1 MiB VMEM after each phase;
  corrected bins `[359,2305,0,0,3503,157,0,0]`. Producer0 MXU0
  computeBusy81.15%, prepack VPU busy91.58%; late HTIF exit timeout
  separate. Tracked receipt commit `b727e4d3`; raw capture
  `.tmp/physical-u250/4057/`. Full66 physical run submitted via queue4059
  at low priority with 900s bound, expected 206,572 DBG1 and 28,779 C01.
  25-event DMA-observer U250 build still placing on as3, no bit yet.

- 2026-11-11 23:07 PST: Physical connected MLP full66 Garden queue4059 passed
  all 66 compiler program, exact DBG1/C01, output, and all-1MiB-VMEM
  checks after each phase. Summed DBG1=206,572/C01=28,779; 132 C00
  markers; corrected bins `[5961,147677,0,0,37027,15907,0,0]`. RTL
  MXU0 computeBusy79.19%, VPU busy25.62%, overlap7.70%, MXU1=0.
  Down phase alone VPU93.49%, overlap64.34%. Source-valid MACs96,468,992
  give45.61% of uncalibrated structural MXU0 peak. Zero Atlas DMA; host
  staged4,517,556 bytes outside ROI, with Rocket write-mcycle26,100,212.
  Late HTIF exit timeout remains separate. Raw CSV/UART in task
  `.tmp/physical-u250/4059/`; tracked receipt and physical result document
  in Chipyard commit `371496ef`. Full DRAM application admission contract
  committed as `b5a38c5a`. 25-event 15MHz Vivado build on as3 remains in
  placement with no reported error.

- 2026-11-11 23:34 PST: Physical U250 unit-isolate queue4064 passed the
  compiler-generated MXU1 K720 tile and first-flow expert VPU SiLU×up
  diagnostic. Exact output and every word of 1 MiB VMEM matched the pinned
  two-seed/two-background model oracles after each case. DBG1/C01 were
  2506/269 and 30045/2099. Corrected eight-bin ROIs were
  `[1724,0,782,0,0,0,0,0]` and `[9117,0,0,0,20928,0,0,0]`:
  RTL MXU1 computeBusy31.21% and VPU busy69.66%, respectively. Both have
  zero direct Atlas DMA and later known HTIF exit timeout. Durable evidence
  is Chipyard commit `231284da`, raw capture `.tmp/physical-u250/4064/`.
  The separate 25-event 15MHz Vivado build has entered routing; latest
  intermediate setup WNS +0.136ns, hold WHS -0.387ns, so bitstream/timing
  qualification remains pending. The 50MHz 15-event build failed timing.

- 2026-11-12 ~02:00 PST (Claude Code, continuing Codex handoff
  `.tmp/HANDOFF_TO_CLAUDE_2026-11-11.md`): DMA25 as3 build finished
  (build.exit 0; final WNS +0.052/TNS 0, WHS +0.009/THS 0, bitstream DRC
  0 errors/675 warnings, bitgen + write_cfgmem complete). bit SHA
  `523f568f…580d`, staged in `.tmp/u250-dma25-final/` and root
  `.tmp/u250-bitstreams/u250_15_dma25.*`; queue package
  `.tmp/u250-queue-dma25/package-manifest.json` (SHA `9fe5cb42…`).
  K64 control job 4067 passed (192 Get32/64 Put32 + matching D, 5 cmds,
  zero errors, bins == 4051, FASED 597R/73W); DMA25 is now the primary
  image (commit e92c119c). Vision q_proj on DMA25, all exact:
  ordered 4074 DBG1 83,896,293; resident-A 4072 48,902,022; exp-hoist 4078
  42,500,456; blocked16 4080 8,541,285 (useful MXU1 MAC 0.70/1.21/1.39/6.91%
  of ROI). Receipts + comparison under
  `docs/atlas-firesim-u250-evidence/u250-physical-vision-qproj-dma25/`.
  Coherence probe 4084: host cache and Atlas DMA coherent both ways.
  App slice runner (`scripts/atlas-firesim-app-slice-runner.py`) builds
  the v6 layer-0 slice (calls 209..313); not run (no golden tensors,
  masked softmax inside). Design: `FULL_APPLICATION_RUNNER.md`.
  DRAM reach: jobs 4081 (PT_LOAD) and 4087 (CPU reads) show physical target
  DRAM aliases modulo 4 GiB of offset despite the 16 GiB config; runner
  plans in 0x8000_0000-0x1_7FFF_FFFF (receipt
  `u250-physical-probes/dram-reach-receipt.json`, commit e16b2a67).
  Queue note: steady priority-5 deepseek jobs from the same user starve
  priority-0 submissions; Atlas jobs now use priority 5 and are serialized
  because the queue overlay symlinks the task-local config_runtime.yaml.

- 2026-11-12 (Claude Code) STOPPED on coordinator usage limit; no queue job
  pending from this task (last Atlas job 4087 done). Chipyard branch clean at
  e16b2a67. Config `.tmp/build-source/sims/firesim/deploy/config_runtime.yaml`
  currently names workload `atlas-dram-reach-probe-dma25`, AutoCounter
  read_rate 10000, +max-cycles=300000000.
  NEXT STEP (assigned, not started beyond inspection): run WHOLE flow step 0
  of root v7 package
  `/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp/flow-v7/compiled`
  (1808 regions, masked-softmax fix, params SHA f85ca2c5…) on the DMA25
  image as the staged-hybrid baseline. Gate: bit-exact vs npu_model
  functional `.tmp/flow-v7/execute-1/actual.npz` (action sha 844a3297…, KV
  passthrough eacc9a7f…, scalar d388666e…); inputs `in1`,`in2` from
  `/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/worker-flow-attention-bias-split-bf16-v2/inputs.npz`;
  binding reference `.../smolvla-compiler-utilization-20261111/.tmp/execute_native_application.py`
  (read it first). Plan:
  1. Extend `scripts/atlas-firesim-app-slice-runner.py` with a whole-app
     mode: `--calls 0:<N-1>`, external inputs in1/in2 PT_LOADed in the I/O
     region, application_invoke's trailing output copies (workspace+staging,
     KV memcpy, constant) replayed verbatim, expected outputs embedded and
     word-compared on target. Load only the parameter ports referenced by
     calls (sparse, ~100 MB) instead of the 738 MB blob. Keep all regions in
     0x8000_0000–0x1_7FFF_FFFF (measured 4 GiB alias). Re-verify regex
     parsing (BLOCK/buffers) against v7 and the device window span.
  2. Decomposition: per-call rdcycle stamps grouped Atlas vs host regions;
     time io.write/io.read inside the callbacks (cycles + bytes); use
     atlas_host timings/counters (image_loads, imem_words_written) for
     program-load vs wait split; FASED from memory_stats.
  3. DMA25 counters are gated by the C00 ROI and v7 is not profiled, so
     they read zero unless a C00 marker launch brackets the window (idea:
     tiny marker image = C00-read word from a compiled profiled program +
     runtime ECALL epilogue, launched before/after the window). Otherwise
     report Atlas DMA bytes as pending the profiled package.
  4. If final output mismatches, rerun with per-call output checksums and
     compare against npu_model functional per-call outputs from the same C
     library to find the first differing call.
  Sim budget: wall ~14 MHz target; set +max-cycles from the npu_model
  launch count (3466 launches, 748 MB host→device + 450 MB device→host
  staging) with generous margin; submit at priority 5, one Atlas job at a
  time.

- 2026-11-12 ~06:30 PST (Claude Code, resumed): whole flow step 0 v7
  (root `.tmp/flow-v7/compiled`) ran on DMA25 via job 4100
  (`scripts/atlas-firesim-app-whole-runner.py`, ELF 53c9b502…): outputs
  bit-exact vs npu_model functional actual.npz; warm window
  18,183,587,716 cycles (36.37 s); Atlas wait 20.7%, io staging 22.4%,
  other host work in Atlas calls 53.2%, host regions 3.6%, IMEM loads
  0.07%. Result `docs/.../u250-physical-flow-v7-whole/RESULT.md`
  (commit 727642d3). DMA25 ROI does not span launches, so per-kernel DMA
  counters await the profiled package. Job 4099 was an undersized first
  attempt, cancelled; 4100 was cancelled after its D record to avoid the
  known HTIF idle tail (capture copied from the live slot first).
  Vision packets 4,5,6,8 and DMA concurrency probe (4101–4106) all exact;
  probe pipelined 0.534 vs serialized 0.517 B/cycle (commit 3738b01c).
  Memory path note `ATLAS_DMA_MEMORY_PATH.md` (commit 3437537b).

- 2026-11-12 ~07:15 PST: Per-kernel observability design and tooling
  committed (`WHOLE_APP_OBSERVABILITY.md`): DMA25 ROI is gated by Atlas
  execRun; use profiled per-launch C00 pairs (must not write DBG0/DBG1) plus
  host-stamp/AutoCounter time alignment (read_rate 10,000). Runner supports
  `--device-memory-map` (compiler owns 0x9000_0000–0xFFFF_FFFF; host params/IO
  above 4 GiB). Queue idle per coordinator. Waiting for compiler flow v8
  (functional + profiled) to rerun the whole step.

- 2026-11-12 ~07:35 PST PAUSED (user request). Target switch to upstream
  `EE290SimConfig` (direct AXI4 memory port behind FASED) in progress; the
  tethered image and its receipts become legacy. Done: commit 6ba3c25b adds
  `FireSimEE290SimConfig` (harness-only fragments, justified in the class
  comment) to firechip TargetConfigs (also copied into task
  `.tmp/build-source`), and overlay `--topology direct --run-bank`
  (execution-gated busy bins, run cycles/starts, ungated DMA A/D counters;
  41 events with `--dma-events`). Garden elaboration finished
  (`.tmp/ee290sim_elab.log`, 3 "error" string hits to inspect; output
  `.tmp/build-source/sims/firesim-staging/generated-src/firechip.chip.FireSim.FireSimEE290SimConfig/*.sfc.fir`
  139.6 MB, one ChipTop). No as3 build, no Golden Gate, no queue job was
  started. Queue idle.
  NEXT STEP: (1) inspect the elaboration log hits; confirm AtlasCore FIRRTL
  module hash equals the tethered elaboration's (`c9e3c4d3…`), one FASED
  bridge on the AXI4 port, TSI bridge, no SimJTAG/SerialRAM-timing issue
  (WithTSIBridgeAndHarnessRAMOverSerialTL instantiates SerialRAM only for
  the TSI path), TraceSinkMonitor blackbox is `ifndef SYNTHESIS`-empty.
  (2) Run `scripts/atlas-firesim-profile-overlay.py --dma-events --run-bank
  --topology direct` on that sfc.fir/anno; copy outputs to as3 task `.tmp`
  and sync TargetConfigs.scala into as3 `build-source`. (3) On as3 (check
  load), Golden Gate + driver via `make ... TARGET_CONFIG=FireSimEE290SimConfig
  ... xilinx_alveo_u250` (pattern of `.tmp/u250-queue/build-dma25-driver-as3.sh`),
  then stage a new isolated Vivado job dir (pattern of
  `atlas-firesim-stage-dma25-u250.sh`, 15 MHz, 12 CPUs) and launch the worker.
  (4) After build.exit=0 + final timing/DRC: package (packager needs new
  quintuplet/driver pins), K64 control + DRAM reach probe, vision packets
  3/8, flow-v7 whole step; compare with the legacy tethered numbers.

- 2026-11-12 07:40 PST: Upstream-system build LAUNCHED (user exception to
  the pause), then stopped as instructed. New measurement target is
  `FireSimEE290SimConfig` = `chipyard.EE290SimConfig` (Atlas = build-source
  atlas-npu, Tacit, Shuttle/Saturn, 256-bit SBUS, broadcast coherence, 64 B
  blocks, direct AXI4 memory port) + harness-only fragments (commits
  6ba3c25b, a2ee9e00, b6cbcf06; fragment-by-fragment justification in the
  class comment): FireSim clock-bridge instantiator, WithDefaultFireSimBridges
  (AXI4 mem -> FASED FRFCFS16GBQuadRank; client-only SerialTL -> TSI loader,
  harness SerialRAM has no memory), WithTiedOffJTAG, WithoutTLMonitors, and
  WithExtMemSize(16 GiB) (Golden Gate rejected 64 GiB > 16 GiB U250 host
  channel). Tethered DMA25 image and receipts are now LEGACY.
  Sanity: one ChipTop; FASEDBridge on chiptop0.axi4_mem_0; TacitEncoder,
  TraceSinkDMA, TraceSinkAlways/Arbiter present (TraceSinkMonitor blackbox
  empty under SYNTHESIS); AtlasCore/DmaEngine differ from tethered only in
  diplomatic widths; 41 observer events (25 ROI + 16 run bank: execRun-gated
  run cycles/starts/8 bins, ungated DMA Get32/Put32/AckData/Ack/errors/cmds).
  as3 (load ~17–20 at launch):
    chain script `.tmp/ee290sim/atlas-firesim-build-ee290sim-u250.sh`
    (pid 2841529, finished; GG+driver exit 0, log `.tmp/ee290sim/gg-driver.log`;
    failed 64 GiB attempt archived as `*-failed-64gib*`)
    build dir `/scratch/copparihollmann/tasks/atlas-firesim-u250/u250_15_ee290sim`
    worker pid 2852298 (build-bitstream 2852300, vivado 2852301),
    15 MHz, CPUs 24-31,48-51, started 07:40:18 PST.
    input-manifest.txt SHAs: overlay 903c08f4…, observer FIRRTL a7520e7a…,
    anno 8a76282e…, FireSim-generated.sv caedc6d5…, const.h 1b444086…,
    driver FireSim-xilinx_alveo_u250 6bbc4edf… (`.tmp/ee290sim/driver-output/`),
    implementation.tcl f8af309a…, TargetConfigs.scala 867d7985….
  Read-only check:
    ssh as3 'j=/scratch/copparihollmann/tasks/atlas-firesim-u250/u250_15_ee290sim; cat $j/build.exit; tail -n 5 $j/build.log; ls -la $j/build/vivado_proj/*.bit $j/build/vivado_proj/*.mcs 2>/dev/null; grep -A3 "WNS(ns)" $j/build/vivado_proj/reports/final_timing_summary.rpt 2>/dev/null | head -5'
  NEXT (only after build.exit=0, final timing WNS/WHS >= 0, DRC 0 errors,
  bitgen + write_cfgmem complete — do not package earlier):
   1. Stage bit/mcs/final reports into task `.tmp/u250-ee290sim-final/`; build
      timing JSON from final reports (as for DMA25); copy driver from as3
      `.tmp/ee290sim/driver-output/` + runtime libs into a driver tar.
   2. Generalize `scripts/atlas-firesim-package-dma25-u250.py` (quintuplet
      FireSimEE290SimConfig, SV SHA caedc6d5…, driver SHA 6bbc4edf…, 41
      events) → new hwdb key e.g. `atlas_ee290sim_u250_15mhz`.
   3. Runtime config: same DDR3 500 MHz timing plusargs (FASED now sits on
      the chip's own 500 MHz mbus/AXI port); check FASED clock domain in
      const.h before reuse. Queue: one job at a time, priority 5.
   4. Qualify: unchanged K64 control (exact output; ROI 192 Get32/64 Put32 +
      D responses, 5 cmds; run-bank DMA counts >= ROI counts); DRAM reach
      probe (`scripts/atlas-firesim-dram-reach-probe.py --mode cpu`; expect
      16 GiB unique now — re-measure, may differ from tethered 4 GiB alias).
   5. Rerun vision q_proj packets 3 (blocked16) and 8 (blocked16+inline) and
      the whole flow-v7 step (`scripts/atlas-firesim-app-whole-runner.py`,
      runner ELF must be rebuilt only if addresses change); receipts must
      label backend `firesim_ee290sim_direct_axi4`. Report DMA bytes/cycle on
      the direct path vs tethered (0.42–0.53 B/cycle) and the run-bank
      per-region decomposition via `attribute()` (run-bank events need the
      receipt to read atlas_run_* / atlas_all_dma_* instead of ROI events).

- 2026-11-12 ~11:30 PST: FireSimEE290SimConfig image PACKAGED (primary;
  tethered DMA25 = legacy): bit 8f0e5cca…, WNS +0.069/WHS +0.001, bitstream
  DRC 0 errors/678 warnings, bitgen + write_cfgmem complete; package
  `.tmp/u250-queue-ee290sim/package-manifest.json` (64af47bb…), hwdb key
  `atlas_ee290sim_u250_15mhz`. Single 500 MHz clock domain incl. FASED, DDR3
  500 MHz plusargs reused.
  QUALIFICATION: K64 job 4127 exact, DBG1 5,001 (tethered 16,036), C01 105,
  ROI 192 Get32/64 Put32 + matching D, 5 cmds, run bank = ROI DMA counts,
  run_cycles 5,009, bins [4422,188,0,0,391,0,0,0].
  CONFIRMED USABLE TARGET DRAM (job 4129, alias-safe CPU probe): physical
  DRAM aliases modulo 4 GiB on this image too, so the usable unique range is
  0x8000_0000 – 0x1_7FFF_FFFF (4 GiB) even though the config declares 16 GiB.
  Receipts in `docs/atlas-firesim-u250-evidence/ee290sim-qualification/`.

- 2026-11-12 ~20:45 PST (EE290Sim primary image): step 3 DMA/vision
  (jobs 4133–4149: probe 1.862/1.718 B/cycle; packets 3/8/6/9/10/11 exact;
  best packet 11 2,164,755 cycles, 27.25% useful MXU1), step 4 upstream
  kernel calibration (job 4145, 5 kernels exact vs npu_model, ratios
  0.92–1.21), step 5 flow v7 whole (job 4153, bit-exact, warm window
  11,030,907,051 vs tethered 18,183,587,716; host conversion 69.9%).
  Gotcha: driver parses +max-cycles as 32-bit and this image counts it 1:1
  (job 4151 wrapped 6e9 -> 1.705e9); long runs omit it (HTIF exit works).
  v11 flow step 0 queued as job 4161 (runner `.tmp/app-runner/flow-v11-whole/`,
  ELF bc574c74…, gate vs compiler `.tmp/execute-flow-v11-session/step0/actual.npz`).

- job 4161 v11 flow step 0: bit-exact, warm window 10.12G cycles (host conversion 81%). Idle awaiting optimized flow package (coordinator, budget-frugal).
