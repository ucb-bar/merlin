# SmolVLA on Atlas: provenance and inherited context (compiled 2026-12-02)

Built read-only from the TASK.md files, handoffs, the root OPTIMIZATION_LEDGER.md and `git log` dates (local
PST). `T=/scratch/agustin/merlin/tasks`, `CY=/scratch/agustin/chipyard/tasks/atlas-firesim-u250/chipyard`.
Agent labels: TASK frontmatter `agent: codex` = Codex. `agent: cx` = Codex sub-agent (inferred: the
2026-11-12 handoff says "Codex agents were asked to checkpoint" and names these tasks). The chipyard task has
`agent: atlas` and wrote `HANDOFF_TO_CLAUDE_2026-11-11.md`, so it was Codex too (inferred). Claude Code took over
around 2026-11-12 00:00 PST. The coordinating Claude session is 5766c680 (the current one: the memory file and
the deck scratchpad both carry that id). Its workers were per-task Claude agents (IDs below) plus sub-agents.

## 1. Timeline

| Date (PST) | Agent | Task folder | What it produced |
|---|---|---|---|
| 11-04 to 11-10 | Codex | `atlas-full-model-integration` | Gemma2/pi0.5 shape inventory, TorchAO E8M0 capture (model2mlir 2e7f5c9), Atlas afe008f DMA-spill fix. Handoff `.tmp/SESSION_HANDOFF_2026-11-10.md`: no push, no PR comments |
| 11-10 17:32 to 11-11 | Codex (cx) | `smolvla-atlas-layers` (primary) | Pretrained SmolVLA capture; first board tiles on Sophia Lake SoC over JTAG; offline 12 h goal (board disconnected); compiler-generated no-DRAM gate/attention/conv/expert proofs; profiled board suite (K720 3,575, Conv 3,713, attention slice 6,305); isolated MXU0/MXU1/VPU board runs; ~50 MHz clock calibration; TACIT audit |
| 11-10 to 11-11 | Codex (cx) | `atlas-smolvla-ablations`, `smolvla-pretrained-capture`, `smolvla-torchao-lowering`, `smolvla-patch-conv`, `smolvla-attention-capture` (empty), `smolvla-throughput-sweep` (empty), `host-iss-vmem-audit` | Size ablations; pinned capture (eaec0ac); TorchAO gate panel; partial K32 patch conv; host ISS/VMEM bridge audit (a367b4a1f). The ablations `.tmp` holds the shared model venv and npu-model pin |
| 11-11 | Codex (cx) | `smolvla-expert-mlp`, `atlas-attention-vmem`, `atlas-attention-all-v`, `attention-query-tail`, `conv-full-gather`, `board-compiler-gate32`, `bulk-gate-k720`, `conv-k768-board-runner`, `attention-board-runner`, `atlas-compiler-counters` | Offline isolates feeding the primary task. Compiler C00 profiling (Atlas 73cfecc, Merlin ce41e34be), profiled K720 package 1b920ada6 (model DBG1 3575), Conv K768 runner, head-0 V/Q/K chains, XLU V (41,311 to 18,642 cycles) |
| 11-11 15:49 to 11-12 | Codex (cx) | `atlas-board-episode-20261111` | Guarded physical runs: head0 17 phases 151,417 (Merlin 1510d9ec5), N128 gate 20,116/18,948 (c7d4ed829), connected MLP 65 phases 476,370 (fdfda5cfc) |
| 11-11 15:49 to 11-11 23:59 | Codex | `atlas-smolvla-cross-system-20261111` (root) | Measurement contract and aggregator (f0945488c, 57663f2a4, 07467d8d2), UTILIZATION_METHOD/ROOFLINE/LEDGER docs, main handoff `.tmp/CLAUDE_CODE_HANDOFF_2026-11-12.md` |
| 11-11 15:49 to 11-11 | Codex (cx) | `smolvla-compiler-utilization-20261111` | Compiler prefetch/precise slots (Atlas 907c0358/ad79f25/2e99219), connected MLP 66 phases at 206,572; native full-flow v6 (1856 regions, refuses at masked softmax); prefix mask normalization; handoff `.tmp/HANDOFF_2026-11-11.md` |
| 11-11 18:59 to 11-11 23:59 | Codex | `atlas-unit-utilization-20261111` | Isolates, MXU1 A-resident 583a0d1, MXU0 c9cf811/624fe1d, exponent hoist 89cd2e2, 32-image profiled gate packet; handoff `.tmp/CLAUDE_CODE_HANDOFF_2026-11-12.md` |
| 11-11 15:49 to 11-11 23:58 | Codex (inferred) | chipyard `atlas-firesim-u250` | U250 FireSim tethered image (15 MHz bit b200bf8a), queue route, jobs 4048 to 4064 (K32, K64 DRAM, N128 pair, full gate, MLP full66, isolates) |
| 11-12 00:47 onward | Claude, root (coordinator + 3 implementation agents) | root | Select-keep masked softmax (Atlas 0aded2d); first exact flow step (root flow-v7); device-resident steps 0-4; byte views; weights at bind; session_inputs; clamped-tail softmax (11-12 23:16); ledger; decks |
| 11-12 | Claude (agents a4a77da83250a5a19 and others) | compiler task | Flow v8 to v14, prefix v9 to v12, decode v1, embedding_device, value numbering, session hoisting, concat sinking, 10-step quality, e2e driver |
| 11-12 | Claude (opt agents a253e54c618bb13a5, a992de6c0934b06c1) | unit task | blocked-a-vmem, factor hoist, inline stores, batched QK/PV, f32 to bf16 route/fold, chain fusions, weight-stream, compile-time fixes, PV counted swap, DMA calibration |
| 11-12 | Claude (FireSim agent aace9bab1e87241ca) | chipyard | DMA25 image, vision ladder jobs 4072 to 4106, flow v7 tethered 4100, EE290Sim direct-AXI image, jobs 4127 to 4163 |
| 11-12 | Claude (Track B and sub-agents) | board task | Board blocked by USB permissions. Built packages (expert MLP 176, expert layer 259, LM MLP 444, LM layer 569, attention 80/119), SigLIP WIP 53eb037e8. No physical runs |
| 11-13 00:00 to 12:26 | Claude (root session 5766c680) | root, chipyard | SigLIP phase probe; decode on FireSim 4215/4216; tethered p11 4217; flow cap resubmit 4221; deck rebuilt to 10 slides (out10 11:51, build4.py 12:26); sercal fit started 12:25 |
| 11-13 to 12-02 | none | | No activity found. No live model, e2e or sercal process today (pgrep) |

## 2. Provenance of results used in the slides

| Result | Value | Who / date | Task | Commit / receipt |
|---|---|---|---|---|
| q_proj ordered (npu_model) | 32,752,444 unprof / 32,752,450 prof; 1.80% | Codex unit, 11-11 | unit | receipt `.tmp/vision-full-fullpass-model317.json`; oracle model2mlir 964a038 (SHA e64b0662) |
| q_proj ordered (FS tethered) | 83,896,293; 0.70% | Claude FS, 11-12 ~01:16 | chipyard | job 4074; `CY` dee85626, `docs/.../u250-physical-vision-qproj-dma25/` |
| A-resident | npu 19,167,997 (prof 19,168,003); 3.08%. FS tethered 48,902,022; 1.21% | Codex (Atlas 583a0d1, 11-11 21:30); FS by Claude | unit / chipyard | model2mlir f54e7e8 receipt; job 4072, dee85626 |
| Exponent hoist | npu 16,616,930; 3.55%. FS tethered 42,500,456; 1.39% | Codex (89cd2e2, 11-11 23:56); proof finished and packet by Claude | unit / chipyard | Merlin a70341a76 (packet); job 4078, 1a9b3f11 |
| blocked-a-vmem 16 rows | npu 4,310,369; 13.7%. FS tethered 8,541,285; 6.91%. Direct-AXI 3,729,891; 15.8% | Claude opt, 11-12 01:12 to 01:29 | unit / chipyard | Atlas c68ac2e/589dedb/99b44cb; packet Merlin ba9f5e702; job 4080 (1a9b3f11); direct jobs 4137/4139/4141/4143 (32b48f98) |
| + factor hoist + inline stores (16 rows, packet 8) | npu 3,081,561; 19.1%. Tethered 6,938,672; 8.5%. Direct 2,637,343; 22.4% | Claude, 11-12 02:11 / 05:24 | unit / chipyard | Atlas 96fc33c, de9a495; packet Merlin 309a18019; tethered jobs 4101-4106 (3738b01c); direct 32b48f98 |
| + weight streaming (opt-in) | 16 rows (packet 11): npu 2,611,409. Direct 2,164,755; 27.25%. Tethered 6,824,976; 8.64%. 8 rows (packet 10): 3,915,651 to 3,497,111 npu, direct 2,801,778 | Claude, 11-12 19:04; tethered 11-13 | unit / chipyard | Atlas 770d2c0; Merlin 17532483d (p11), 86a1c078e (p10); direct 9de45770; tethered job 4217, evidence `docs/.../u250-physical-tethered-qproj-p11/` is UNCOMMITTED |
| Expert MLP tile, 45.6% useful MXU0 | 206,572 DBG1, 66 phases; RTL MXU0 busy 79.19% | Codex FS + Codex compiler, 11-11 23:07 | chipyard / compiler | job 4059; `CY` 371496ef `docs/.../connected-mlp-prefetch/physical-full66-receipt.json`; model Merlin 71482478d |
| Expert gate | full M50xN2048xK720 (32 images) 365,280; 19.71%. N128 true chain 20,116/18,948 | Codex, 11-11 | chipyard | job 4055 (33a2a0a0); jobs 4052/4053 (0ac6daa4) |
| K720 | silicon 3,575 DBG1 / 589 C01 | Codex (cx), 11-11 | smolvla-atlas-layers; board-episode | Merlin e4c9ef7b7 (import of bulk-gate-k720 1b920ada6), log SHA ab224741...; control rerun `board-episode/.tmp/k720-profiled-control-20261111.log` SHA 4d61afb5... |
| MXU1 K720 isolate | 2,506 cycles; silicon and U250 job 4064; 28.73% | Codex, 11-11 | primary / chipyard | silicon log c97893a8...; `CY` 231284da |
| SiLU | VPU SiLUxup U250 30,045; 68.16% op-mix nominal. SiLU32 npu 531 cyc | Codex, 11-11 | chipyard / primary | job 4064, 231284da / 475655f3; Merlin ecc717094/2305ba539/ca1195dc1 |
| Silicon head0 attention | 151,417 cycles, 17 phases, 23,550 instr | Codex (cx), 11-11 17:47 | board-episode | Merlin 1510d9ec5 `evidence/head0-connected-board-20261111/`; log SHA 02d549b6... |
| Silicon gate / gate+PACK | 20,116 / 18,948 (-5.81%) | Codex (cx), 11-11 18:02 | board-episode | Merlin c7d4ed829 `evidence/gate-quantized-chain-board-20261111/` |
| Silicon expert MLP | 476,370 cycles, 65 phases (one M32/N32 down tile) | Codex (cx), 11-11 18:57 | board-episode | Merlin fdfda5cfc; log SHA 00a5b3f3...; source compiler a4a357ad3 |
| f32 to bf16 fold | removes ~276/553 conversion launches | Claude, 11-12 | unit, compiler | Atlas 5ac40fe; Merlin 520868409 (+ Atlas 67cd40f) |
| Pointwise chains | e.g. RMSNorm x3 1,952,107 to 326,536 | Claude opt, 11-12 18:24 / 18:38 | unit | Atlas c0c0b12, fb3fbba; evidence unit `.tmp/chain/` |
| Byte views | gate v9b: launches 3034 to 2488; between-launch 1192.7 to 444.1 MB | Claude root, 11-12 17:59 | root | Merlin 85e25debc, Atlas 217ae8a; `.tmp/dr/gate-v9/compare.py` |
| Value numbering | quantizer regions 180 to 148 (dry plan) | Claude compiler, 11-12 18:34 | compiler | Merlin a83e449a4, Atlas e4705df |
| Session hoisting / concat sinking | step 1252 to 1060 to 1044 regions | Claude compiler, 11-12 19:09 / 19:18 | compiler | Merlin 47a2ce7f0, 00777bfe9; Atlas f4a540b, 5258cff, 10cfab9 |
| FP8 weights at bind | 341.8 MB between-launch (-71.3%); 102.25 MB at bind | Claude root, 11-12 18:06 to 18:11 | root | Merlin 971650a9d; Atlas 73beece/461d71d/83b18b9 |
| Flow v7 (first exact flow step) | 3,466 launches; 1,888,435,306 timed cycles; rel RMS 0.556% | Claude root, 11-12 ~01:00; profile by Claude opt | root, unit | root `.tmp/flow-v7/execute-1/receipt.json`; Merlin 36786b84d `unit/.tmp/flowprof/flow-v7-timed-profile.json` |
| Flow v11 (0 host regions) / v13 / v14 | 12,106 launches / 756,217,867 / 632,141,467 | Claude compiler + opt, 11-12 | compiler, unit | compiler `.tmp/compile-flow-v11`, `-v13`, `-v14`; unit `.tmp/flowprof/flow-v13-aggregate.txt`, `flow-v13-vs-v14.txt` |
| FS flow tethered v7 | 18,183,587,716 (Atlas 20.7%) | Claude FS, 11-12 05:59 | chipyard | job 4100; `CY` 727642d3 `docs/.../u250-physical-flow-v7-whole/` |
| FS flow direct-AXI | 4153 v7 11.031G; 4161 v11 10.120G; 4162 views+params 7.832G; 4163 views 9.700G | Claude FS, 11-12 21:33 to 23:02 | chipyard | 83f8965b, 9358766e, 0cbc40f7, 99b7b65a |
| FS decode v1 | direct 93,054 (job 4215); tethered 132,010 (job 4216) | Claude, 11-13 | chipyard | evidence dirs `u250-physical-{ee290sim,tethered}-decode-v1` UNCOMMITTED |
| Full-model compile | prefix v11 2136 regions, 0 host; prefix v12 2066 regions (softmax fix); flow v14; decode v1 [1,50,6] | Claude compiler, 11-12 to 11-13 00:45 | compiler | `.tmp/compile-prefix-v11`, `-v12`, `compile-flow-v14`, `compile-decode-v1`; Atlas 99931ae/85ed7cb embedding |
| Softmax clamped tail | max(d,-80) before exp; unblocks SigLIP L1 (span 83) | Claude root, 11-12 23:16 | root | Merlin 4e3c4a3ca, Atlas 6164cfc/51b5fb0; `.tmp/softmax-clamp/siglip-softmax-domain.json` |
| Accuracy, 10 flow steps | v11 rel RMS 0.57% to 9.76% (like-for-like); FP8 source vs F32 4.08% at step 9 | Claude compiler, 11-12 | compiler | `.tmp/execute-flow-v11-session/quality-decomposition.json` |
| Roofline / VMEM fit | MLP bound 57.194%; model-link 40% bound; M50 ceiling 9.1%; flow ceiling 9.6%; tapeout ceilings vision 65% / language 6.0% / flow 2.7% | Codex (MLP bounds, 11-11); Claude (fit and ceilings, 11-12/13) | unit, root | unit Merlin 4e52491d5 `CONNECTED_MLP_RESOURCE_BOUNDS.md`; root Merlin 07efe4a84; root `.tmp/UTILIZATION_REPORT.txt`; fit analysis is ledger prose only (no receipt found) |
| npu_model DMA calibration | fixed 167-cycle latency + 16 cyc/beat: 0.996 / 0.963 vs FS; job 4145 kernels 0.92-1.21 | Claude opt + FS, 11-12 ~20:00 | unit, chipyard | unit `.tmp/dbuf/cal/`, `run_cal.sh`; `CY` 9c49c864 |

## 3. Key decisions and user steering

- No push, no main merge, no PR comments or external messages (since 11-10). Preserve Nicolas's commits.
  PR63/PR50 ran full TinyLlama, not SmolVLA. Do not claim otherwise.
- 11-10: offline-only, board disconnected. Strict no-DRAM, zero DMA. Admission is 1 MiB VMEM / 64 KiB IMEM.
  Target was 70%/70% MXU/VPU.
- 11-11: the user rejected an early "completion" as too narrow. The goal is full layers, then the full
  1 prefix + 10 flow + 1 decode chunk. Reduced board diagnostics must not constrain npu_model or FireSim.
- 11-11: build a compiler, not hand-written Atlas streams. Hand streams count only as references. Tell the
  user when a pass or route is added.
- 11-11: unit-isolated MXU0/MXU1/VPU tests first, then sustained overlap. Directory cleanup is deprioritized.
- Utilization honesty: busy is never useful. Report useful MAC/(1024*cycles), RTL busy, model busy and system
  latency separately. Aim for 70-80% but never promise it for full inference.
- FireSim realism: exercise actual Atlas DMA into FASED DDR3, not host staging only. Stop Verilator metasim
  sweeps. Optimize for warm system latency, where DMA, program loads, dispatch and staging all count. npu_model
  is for screening. The warm boundary is `inputs_and_weights_ready_in_dram_to_outputs_ready_in_dram`.
- Use garden `firesim-queue` (garden-local U250, BDF 42:00.0, priority 5, one job at a time). No sudo. Never
  flash other users' cards (a17). Preserve taped-out functional RTL; observers are passive only.
- No host fallbacks. "No host regions" became a directive on 11-12. Host ping-pong must stay visible.
- Proofs and refusals: fail-closed guards. Do not widen softmax guards; all-masked rows are refused under an
  explicit nonempty policy. Keep refusal parity (SiLU out-of-domain). Every claim needs a two-seed exact
  oracle. Never mix profiled and unprofiled binaries, or mutate a packet after handoff.
- 11-12: the user revoked ask-before-every-board-test. Use judgment on destructive operations.
- 11-12: the user confirmed decode is LeRobot [1,50,6]. Keep the [1,50,32] state hash.
- 11-12 07:35: the FireSim target switched to direct-AXI `FireSimEE290SimConfig`, with tethered marked
  "legacy". Reversed for slides 11-13: FireSim numbers come only from the taped-out SoC config
  (`FireSimEE290TetheredConfig`, DRAM via 32-bit serial TL). Tag every chart [Measured: npu_model |
  FireSim, tapeout config | silicon] or [Analytical]. Silicon has no busy counters, only cycles.
- Deck style: at most 10 slides, no subtitles, footers, shadows or Q&A slides. Prefer charts. No internal
  build names (say "first exact build", "+ blocked matmuls"). Be frugal with subagents.
- AGENTS.md: do not touch Firestation or firesim-tailscale (Nicolas's machine; STOP order since 11-10).

## 4. State and open items (newest evidence 11-13 12:26; idle since)

- Full inference has not run end to end. e2e baseline v2 (prefix v12, then flow v14 x10, then decode;
  `compiler/.tmp/run-e2e-baseline-v2.sh`) last wrote `e2e-baseline-v2/prefix/execution/progress.json` at
  11-13 12:24: "running", 132,096 launches, 3.96G instructions. No process exists now, so it is dead and
  unfinished (inferred). v1 failed at prefix region_142 softmax, which the clamped tail fixes. e2e-opt-v1 was
  cancelled. opt-v2 preamble and opt-v3 step (863 regions) are emitted but not executed end to end
  (inferred).
- FireSim: job 4221 (tethered flow step 0, cap 4294967295) has no recorded result. Jobs 4219/4220 hit the
  wall timeout and lost the uartlog. `CY` has uncommitted evidence dirs (decode x2, tethered p11) and a
  modified `scripts/atlas-firesim-app-whole-runner.py`.
- +max-cycles caveat: the driver parses it as 32-bit. The direct image counts 1:1 (job 4151 wrapped 6e9 to
  1.705e9). The tethered image counts 5x (max ~21.5G target cycles) and never exits on HTIF; results print
  before the cap. Submitter cb47d039 rejects overflowing values. Target DRAM aliases modulo 4 GiB, so keep
  every buffer in 0x8000_0000 to 0x1_7FFF_FFFF.
- Numerics: Atlas BF16 arithmetic drift reaches 9.76% at flow step 9. Softmax/RMSNorm expected bytes come
  from npu_model RtlNumerics (no independent bit-exact softmax oracle). The clamped tail was measured only on
  SigLIP, not on SmolLM2/expert softmax. Prefix KV rel L2 vs TorchAO is 6.86%.
- Opt-in, not default: chain routes (`ATLAS_POINTWISE_QUANTIZE_CHAIN=1`), weight-stream
  (`ATLAS_QLOOP_WEIGHT_STREAM=1`), 16-row (`ATLAS_QLOOP_BLOCK_PRODUCTS=384`), views, weights at bind, session
  hoisting. The PV counted swap 91f144c is default on.
- Open compiler work: VPU admission epilogue, so producers write directly to the arena (device-resident item
  3); exact_float remainder ea3fa0514a32; fused FP8 matmul epilogue (needs matmul+pointwise+quantize);
  cross-column prefetch (12% at most); pointwise wrapper host conversion is ~4.0G (52% of the 7.83G window).
- Board: blocked by laptop WSL USB. `coppa` is not in plugdev and the FT2232H is not attached. Packages are
  ready but unrun (66/176/259/444/569/80/119 phases). SigLIP generators are WIP at 53eb037e8. The collector
  rejects mixed upload categories.
- sercal (tapeout-config DMA fit, root `.tmp/sercal/run.sh`) started 11-13 12:25. Its logs are empty: not
  completed.
- Deck: `build4.py` and `graphpass.py` (12:26) are newer than `out10.pptx`/the deck (11:51), so the deck may
  lag the builder (inferred).

## 5. Where things live

- Root task `$T/atlas-smolvla-cross-system-20261111` holds Merlin, Atlas-MLIR and model2mlir worktrees
  (Merlin 4e3c4a3ca, Atlas 51b5fb0). Its `.tmp/` has: OPTIMIZATION_LEDGER.md, the main handoff,
  `flow-v7/`, `dr/` (device-resident gates v8/v9), `softmax-clamp/`, `upstream-kernels/`,
  `u250-bitstreams/`, UTILIZATION_REPORT.txt and DEVICE_RESIDENT_*.md.
- Compiler task `$T/smolvla-compiler-utilization-20261111`: Merlin b31fc8e22. Its `.tmp/` holds the
  compile-flow-v6..v14, compile-prefix-v9..v12, compile-decode-v1, *-opt-* and e2e-* builds, plus
  build-*.sh recipes and execute_*.py runners.
- Unit task `$T/atlas-unit-utilization-20261111`: Atlas 91f144c, Merlin 17532483d. Its `.tmp/` has the
  FireSim packets 1-11 (`PACKETS_FOR_FIRESIM.md`), `flowprof/`, `dbuf/` (+ cal), `chain/`, `blk/`, `env.sh`.
- Board task `$T/atlas-board-episode-20261111`: Merlin 53eb037e8. Evidence is under
  `merlin/examples/atlas/whole-model/evidence/`; packages are in `.tmp/*-board-package-*`.
- FireSim: `CY` (branch `atlas/atlas-firesim-u250`, 99b7b65a). Evidence lives in
  `docs/atlas-firesim-u250-evidence/`; raw captures in task `.tmp/physical-u250/<job>/`; packaged images in
  `.tmp/u250-queue{,-dma25,-ee290sim}/`. as3 builds are under `/scratch/copparihollmann/tasks/atlas-firesim-u250/`.
- Measurement method docs (root Merlin `examples/atlas/whole-model/`): UTILIZATION_METHOD.md,
  CONNECTED_MLP_ROOFLINE.md, UTILIZATION_LEDGER_2026-11-11.md, MEASUREMENT_CONTRACT.md.
- Model venv: `$T/atlas-smolvla-ablations/.tmp/model-venv/bin/python`. npu-model pin:
  `$T/atlas-smolvla-ablations/.tmp/npu-model` (74982e7).
- Deck: `/home/agustin/work-index/11_13_Team_Updates.pptx` (+ `.pdf`, `11_13_Model_Mapping_Slides.pdf`),
  11-13 11:51. The older `11_13 Team Updates.pptx` (with a space, 11-12 19:51) is superseded. Builder:
  `/scratch/agustin/tmp/claude-2621/-home-agustin-work-index/5766c680-f707-43a6-b1e1-d54cebcea807/scratchpad/deck/build4.py`
  on `stage10.pptx`, with `results.json` for pending FireSim numbers.

## 6. Source contradictions and ambiguities

- The ledger mixes binary identities. The ordered row uses profiled 32,752,450, but A-resident uses
  unprofiled 19,167,997 (profiled is 19,168,003). The Codex handoff said not to mix them.
- "v7" means two builds. Root `.tmp/flow-v7/compiled` has 1808 regions, the select-keep fix, and runs
  exactly; this is the "first exact build" used by the ledger and FireSim 4100/4153. Compiler
  `compile-flow-bf16-v7-lifted` has 1856 regions and stops at softmax. Root device-resident "gate v8/v9/v9b"
  are separate names: FireSim 4162/4163 are gate-v9b, not flow v9.
- The FireSim primary image flipped. Ledger and FireSim TASK (11-12) say direct-AXI is primary and tethered is
  legacy. The 11-13 user feedback (memory) says slides must use the tethered/tapeout config only. The ledger
  header still says "primary since 2026-11-12".
- The deck has two files and changing slide ranges. The ledger says `11_13 Team Updates.pptx` slides 7-18,
  then "21 slides (7-27), build3.py on stage7". Memory says `11_13_Team_Updates.pptx`, max 10 slides,
  build4.py on stage10.
- The N128 gate pair 20,116/18,948 appears both as silicon (board-episode c7d4ed829) and as U250 jobs
  4052/4053. Both are real and agree (no-DRAM resident image). The Codex handoff table lists only the U250
  receipt, then credits the silicon "retained receipts" in prose.
- K720 silicon has two runs with the same 3,575: one in smolvla-atlas-layers (log ab224741...) and the
  board-episode control (log 4d61afb5...). Model total cycles are 3,582 vs DBG1 3,575/3,576 (profiled vs
  unprofiled).
- The 45.6% MLP and 20,116/18,948 numbers are on the tethered 15-event image. The q_proj ladder's "tethered"
  column is the DMA25 tethered image (jobs 4072-4106). Both are tapeout config, but they are different
  bitstreams.
- AGENTS.md labels `firesim-tailscale` as "Garden". Root TASK.md says firesim-tailscale is a VU19P host,
  and the U250 actually used is garden-local via firesim-queue. Treat both firesim-tailscale and firestation
  as off-limits.
- Codex's 10-step drift was 0.61% to 11.5%, measured against a mismatched KV reference. The like-for-like
  value is 0.57% to 9.76%. Use the latter.
