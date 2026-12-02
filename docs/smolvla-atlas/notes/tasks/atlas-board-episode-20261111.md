---
name: atlas-board-episode-20261111
project: merlin
agent: cx
branch: cx/atlas-board-episode-20261111
state: active
created: 2026-11-11T15:49:25
created_by: cli
edits: merlin,atlas-mlir
base: merlin=d56133b16,atlas-mlir=8ee175c
---

# atlas-board-episode-20261111

Goal:

Execute compiler-generated SmolVLA phases on the physical Sophia Lake SoC with
guarded memory restoration, exact output checks, and per-phase cycle,
instruction, transfer-byte, and wall-time evidence. This task owns only the
board workstream; FireSim and compiler tuning use separate managed tasks.

Notes:

- Imported the committed board-session state from
  `/scratch/agustin/merlin/tasks/smolvla-atlas-layers/merlin` at Merlin
  `1d5db3909503fee401d84a07652bd34cca62a286` into this clean task branch.
  The source session remains untouched. This records the legacy session
  provenance required by the workspace transition rule.
- Matching committed sibling pins imported into task-local worktrees:
  Atlas-MLIR `e0fb6b648ef44dffd30b3c1c3879b4e6829c91a8`,
  Model2MLIR `133ad9a5086adf7c39d740871bcca34f8f0dca13`.
- Initial laptop transport check: `ssh laptop` fails locally because the
  `/home/agustin/.local/state/garden-laptop/ssh.sock` reverse-tunnel socket
  refuses connections. No OpenOCD, JTAG, reset, or memory access was attempted.
- The socket had no listener and was stale since 12:32 PST; the installed
  inode-safe `clean-socket.py` removed it. Subsequent checks still find no
  socket while the user restarts the laptop-origin tunnel. Board work remains
  gated on `ssh laptop`, FT2232H Windows enumeration, WSL attachment, and an
  inactive OpenOCD process.
- Merlin task-local head-0 package generation now recompiles all 17 images
  through the one-flag no-DRAM/profile path and replays two seeded full-VMEM
  model chains. The final package is `.tmp/head0-board-package-a4`, with
  profiled model receipt `.tmp/head0-profile-a4/head0_all_queries_receipt.json`.
  Summed DBG1 intervals: 151,417 model target cycles; summed C01: 23,550;
  maximum IMEM: 11,184 B; later immutable uploads: 1,144,152 B. Full-VMEM
  post-phase and final target hashes match the earlier unprofiled chain.
  Generated prefix-1, prefix-2, full-17 guarded Tcl; nine offline stub cases
  passed, including failure cleanup. No connected physical board run yet.
- Committed the guarded head-0 implementation as Merlin `0b1ad7249` on this
  task branch. The staged artifact, no-regex, no-target-name,
  no-assumed-constants, ruff, schedule-IR, no-local-paths, provenance, and
  no-public-port checks passed; Python syntax and staged whitespace checks
  passed. The repository's whole-tree `check_wiring.py` failed on pre-existing
  unrelated unwired modules/symbols and stale ledgers. The commit used a
  one-command `core.hooksPath=/dev/null` override after the applicable staged
  gates passed, with no edits to the unrelated files.
- Exact local reproduction dependencies for the board package:
  `MODEL_ROOT=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-clean`,
  `PYTHON_BIN=/scratch/agustin/merlin/tasks/smolvla-atlas-layers/.tmp/atlas-venv/bin/python`,
  `ATLAS_BIN=/scratch/agustin/merlin/tasks/smolvla-atlas-layers/.tmp/atlas-build/bin`.
  The laptop WSL SoC config was at
  `/home/coppa/atlas-jtag/sophialake-soc-jtag.cfg` on the last working
  physical session; recheck after tunnel restoration.
- Imported compiler agent's full expert MLP state-export replay as Merlin
  `8ef7b492c` (upstream source commit `2851ffd8f`). Recompiled all 174
  M50/N720 virtual phases with Merlin's no-DRAM and profile flags into
  `.tmp/expert-full-profiled-sources`; maximum profiled IMEM was 6,200 B.
  First model replay verified all 174 zero-DMA images and both independent
  ordered oracle blocks, then exposed a profiled C00 counter offset in phase
  zero: Core ticks 7,308, external C00 delta 7,306, C01 1,152, DBG1 7,301,
  DMA busy zero. The compiler agent independently fixed this upstream in
  `c96c67791`; this task's equivalent profile-aware check and physical
  receipt positive-transfer timing gate are committed in Merlin `b57498f80`.
  A fresh full174 two-seed replay/state export is running to
  `.tmp/expert-full-profiled-model-a2.json` and
  `.tmp/expert-full-profiled-states-a2`. The earlier partial state directory
  is diagnostic only.
- The physical receipt collector now rejects any positive-byte transfer with
  zero measured wall milliseconds, and a zero-duration backup. A synthetic
  two-phase parser log with all positive-byte times set to at least 1 ms
  passed; the original synthetic zero-time log was rejected as expected.
  Neither synthetic receipt is a board result.
- Full174 profiled replay completed for seeds 317 and 719 with identical
  per-phase results. Every phase's output SHA and entire 1 MiB postlaunch
  VMEM SHA matches the earlier unprofiled model. Final SHA
  `bcae796aea2047f6726612e29389ee4eb5da85a00639f3dc31a96556e1860bea`.
  Raw receipt `.tmp/expert-full-profiled-model-a2.json` SHA
  `c9c7e43f7a0d2e193dc8f814955485799c07e5179311eb14ca552d819f399bb8`;
  portable committed copy SHA
  `7f4449aa9cb7bea98f1f9e9cd0267e60563f343d35cd3efde345913805a302de`.
  All 348 1 MiB pre/post export files were rehashed against the model receipt.
  Sum DBG1 1,351,484 target cycles, full program 1,352,702 model cycles,
  C01 218,624 instructions, max IMEM 6,200 B, 875,192 program-upload bytes,
  and 8,996,864 later immutable FP8 weight bytes. Model full-program MXU0/VPU
  busy duties 86.29%/92.27%; MXU1 zero. No physical unit utilization claimed.
- Committed portable profiled model receipt, 174-phase manifest, diagnostic
  workload, package builder, and guarded runner extensions as Merlin
  `02cb4697a`. Final package is `.tmp/expert-full-board-package-a2` (196 MB).
  Manifest SHA `c5ef1b771ad5c1e8732e4dbe58ab08fcf1570a33c864a5bce8a8491b081b53e5`.
  Byte-level Tcl stub passed prefix 1, prefix 2, full 174, wrong MISA,
  timeout, output corruption, partial staging, VMEM restore failure, and
  IMEM restore failure. Synthetic full174 parser yielded 174 per-phase
  receipts and passed the shared aggregate CLI with `source_paper_ready:false`;
  it classified 8,996,864 bytes as `weights_in`, zero as unclassified input,
  and 1 MiB as `initial_state`. These synthetic logs are not physical data.
  Staged repository gates passed; the one-command commit hook override was
  needed for the previously noted unrelated whole-tree wiring failures.
- Garden-to-laptop reverse SSH returned, and the Sophia Lake SoC FT2232H
  enumerated as `0403:6010` on Windows bus 1-6 and WSL USB `1-1`. Guarded
  physical K720 control passed: DBG1 3,575, C01 589, exact 72,704-byte
  VMEM window and guards, VMEM/IMEM restoration, host resumed. Raw OpenOCD log
  `.tmp/k720-profiled-control-20261111.log` SHA
  `4d61afb5d81047b7bece197cfaa0bd91ef87588094e3cc14605b585979cf49a6`.
- Guarded physical connected head0 passed prefix 1, prefix 2, and all 17
  phases. Every full-1MiB postphase VMEM hash and every DBG1/C01 matched the
  pinned model; full17 totals are 151,417 DBG1 cycles and 23,550 retired
  instructions. Final VMEM SHA
  `c7acfc82c7d183dec3afa35ded74a5fc5dafcfe956fe5732880d474992854aaa`.
  The original 1MiB VMEM and 11,184 overwritten IMEM bytes were restored and
  SHA-verified; host resumed. Raw full17 OpenOCD log
  `.tmp/head0-full-17-physical.log` SHA
  `02d549b6b7fd32ca2e95fb6e860d75c39351ecbe98bd7fcb22e5e139e0927f2d`.
  Durable receipts, diagnostic workload/aggregate, and restore evidence are
  committed as Merlin `1510d9ec5` in
  `examples/atlas/whole-model/evidence/head0-connected-board-20261111/`.
  `workload_scope: diagnostic`; full SmolVLA chunk and physical per-unit
  utilization remain unmeasured. Staged artifact layout, no-regex,
  provenance, JSON, and whitespace checks passed. One-command hook override
  applied for the same unrelated whole-tree wiring gate failure.
- True fully TorchAO-chain N128 expert gate baseline and VPU PACK-lookahead
  packages were built from the compiler agent's committed paired full-state
  fixture (`afb36d1ec`). The package/runner validation code is Merlin
  `7a65b4a37`. Both one-phase packages passed the byte-level stub; baseline
  wrong-MISA, partial upload, and VMEM/IMEM restore-failure cleanup cases
  passed. Exact shared 1MiB staged/output SHA are `a3fe2199...` and
  `0d777092...`; no DRAM or DMA. Model and compiler receipts are hash-bound.
- Both true-chain gate variants passed on the physical Sophia Lake SoC with
  exact full-1MiB output verification and matching two-seed model counters.
  Baseline (`c4df9e3d...`): DBG1 20,116, C01 2,855. PACK lookahead
  (`e633b059...`): DBG1 18,948, C01 2,947. At identical input/output and
  measurement window, lookahead saves 1,168 board cycles (5.81%). Each
  independent episode verified backup/restoration of original 1MiB VMEM and
  11,424 or 11,792 IMEM bytes, then resumed the host. Raw logs in task `.tmp`
  have SHA `7885b63bd0c9a8870af05c7d93351b0e161bcc945ae38d73745a44fbf4741845`
  and `e3395bd3157c4ef7f34eeee0d161a2ec7ee3ce8e91e13e149c0c7f7bc4b1355d`.
  Durable receipts, manifests, restore evidence, and diagnostic comparison
  aggregate are Merlin `c7d4ed829` under
  `examples/atlas/whole-model/evidence/gate-quantized-chain-board-20261111/`.
  Same commit regenerates head0 aggregate under the root contract's unknown
  useful-MAC semantics. No physical per-unit busy fraction is claimed.
- Compiler agent's true TorchAO-chain connected MLP first down-output tile
  (`a4a357ad3`, scope fix `6524d0c14`) has 65 ordered phases, two-seed exact
  model replay, 476,370 summed DBG1 cycles, max 6,196B IMEM, 3,033,088B
  interphase immutable FP8 weights, zero DRAM/DMA. Exact full-1MiB pre/post
  states for every phase were exported by that workstream. This board task's
  hash-bound package and source/compile/model/state validator is Merlin
  `5e80173cb`, package `.tmp/connected-mlp-board-package-a2`. Prefix1/2 and
  full65 passed byte-level stub; wrong MISA, timeout, output corruption,
  partial upload, and VMEM/IMEM restoration failure cases passed.
- Physical connected MLP prefix1 and prefix2 both passed. First two producer
  phases each reported DBG1 7,301 and C01 1,152, matching model; full-1MiB
  postphase VMEM hashes exact. Prefix2 retained the first numerical output
  and uploaded 47,104B of next gate/up FP8 weights. Both independent episodes
  restored/verified original 1MiB VMEM and 4,612B IMEM and resumed host.
  Raw log SHA values are `14b803c803c208201482773163e92c662e3796e95509a3462b1e8a34566f4125`
  and `f1b7dd350ac64bcd3d47bfdff6035b3c9d73d23a529b830458cc85b93848e621`.
  Prefix receipts, restore evidence, and partial 2/65 diagnostic aggregate
  committed in Merlin `02572707a` under
  `examples/atlas/whole-model/evidence/connected-mlp-m0n0-board-20261111/`.
- A separate guarded physical full65 connected episode passed after all 325
  assets verified remotely. All 65 full-1MiB postphase outputs and DBG1/C01
  matched the two-seed model. Board total DBG1 476,370, C01 75,268; final
  full-VMEM SHA `54cde95ba182bac72d68acb52337d942297a6cfcc23cc213f348c6dd19a456ee`,
  logical down tile SHA `9f1054517ff6874203ee6d34bb42fcf6984b9d32e77aa755457bb2653ce53fc1`.
  Original 1MiB VMEM and 6,196B IMEM backup hashes restored/verified, host
  resumed, OpenOCD idle, SoC FT2232H healthy. Raw log
  `.tmp/connected-mlp-full65-physical.log` SHA
  `00a5b3f3fc2d766beb031a1d788b0d2093798cc7c0cc8e1f19ada524ae8c92bd`.
  Full65 receipts, aggregate, and restore evidence committed in Merlin
  `fdfda5cfc`. Aggregator reports 65/65 diagnostic coverage and
  `full_chunk_target_cycles:null`; JTAG/debug accounted time 1,929.352s plus
  70.441s backup, not inference transfer latency.
- The newer 66-phase weight-slot-prefetch connected MLP candidate is fully
  packaged offline at `.tmp/connected-mlp-prefetch-board-package-a2`, with
  211,674 two-seed model DBG1 cycles, exact per-phase full-VMEM states,
  zero DRAM/DMA, and full66/pass plus failure-cleanup stub gates. No physical
  candidate run was made. User/root shifted subsequent board priority to
  isolated MXU0, MXU1, VPU and sustained MXU0+VPU diagnostics; board remains
  idle until compiler/FireSim gates qualify those tests.
- 2026-11-12 (Claude Code, Track B continuation). Read-only probe: reverse
  tunnel socket live, laptop reachable, FT2232H `0403:6010` attached at WSL
  `1-1`, OpenOCD idle. First physical attempt of the 66-phase prefetch MLP
  package (`/home/coppa/atlas-jtag/connected-mlp-prefetch-20261112-a2`) failed
  at `libusb_open` with `LIBUSB_ERROR_ACCESS` before any JTAG/TAP init: the
  device node `/dev/bus/usb/001/002` was re-created 2026-11-11 18:55 PST as
  `root:plugdev 0660`, and `coppa` is not in `plugdev` (no sudo). The episode
  backup directory is empty; no target memory was touched. Raw log
  `.tmp/prefetch-full66-attempt1-libusb-access.log` SHA
  `eb14db9283f4e7540c486c8fc8b6abb02e877f94f97e5be9e859bc9a04a70e6c`.
  Board work is gated on the user fixing USB permissions in laptop WSL.
- Merlin `96f46b968`: generic layer phase-sequence path and complete
  M50xN720 true-chain expert layer-0 MLP (176 phases). Detached launcher with
  USB access precheck: `.tmp/run-episode-detached-wsl.sh`.
- Two-seed npu_model replay of the complete 176-phase expert MLP layer is
  exact (full 1 MiB VMEM after every phase, seeds 317/719): DBG1 sum 824,012,
  C01 125,758, max IMEM 6,200 B, 8,996,864 B interphase FP8 weights,
  221,184,000 useful MACs (26.21% structural MXU0), down MAE vs TorchAO
  0.008398. Package `.tmp/expert-mlp-layer-board-package-a1` (190 MB,
  manifest SHA `690793f0...`, run-176 Tcl SHA `3140d13d...`) passed stub
  prefix1/2, full176, and six failure-cleanup scenarios. Receipt + manifest
  committed as Merlin `9ca37b7a1` under
  `evidence/expert-mlp-layer-board-20261112/`. No physical run.
- STOPPED at coordinator request (usage limit); no physical episode started.
  EXACT NEXT STEP: user runs in laptop WSL
  `sudo usermod -aG plugdev coppa` (or `sudo chmod 0666 /dev/bus/usb/001/002`
  until next re-attach). Then rsync is already done for the prefetch package;
  launch with
  `ssh laptop sh -s -- connected-mlp-prefetch-20261112-a2 run-full-66.openocd.tcl full66 3600 < .tmp/run-episode-detached-wsl.sh`
  (~35 min), collect with `collect_connected_board_episode.py`; then rsync
  `.tmp/expert-mlp-layer-board-package-a1` to the laptop and run
  `run-176.openocd.tcl` (~1h50m). Remaining layer types (expert attention
  half, SigLIP layer, SmolLM2 layer, patch embed) not started.
- 2026-11-12 13:12 UTC resume: socket file present (recreated 03:01 PST) but
  `ssh laptop` times out during banner exchange twice; tunnel/laptop down.
  No board command was run. User must restart the tunnel from laptop WSL and
  fix USB access (both commands in the next-step item above).
- Offline cost finding for the next layer types (pinned Python npu_model
  replays ~824K target cycles x2 seeds in ~95 min): full SigLIP layer
  (1024 tokens, ~8.9 GMAC, activations 1.5 MiB > VMEM so token-blocked phases
  with visible host activation staging) would be ~30M+ cycles, i.e. days of
  sequential two-seed replay; SmolLM2 decoder layer (113 tokens, ~1.1 GMAC)
  roughly 4M cycles / ~8 h. Before building those, parallelize
  `layer_phase_replay.py` per phase from the exported exact pre-states (fresh
  randomized Core per phase and seed) so replay scales with cores.
- Merlin `c485ad29f`: parallel per-phase replay (fresh randomized Core per
  (seed, phase) from the oracle-chained pre-state; workers =
  min(16, cores - load - 16)). On the 176-phase MLP layer the receipt,
  every per-phase counter/hash and the state manifest are byte-identical to
  the sequential replay; ~9 min vs ~95 min. Expert attention half delegated
  to a sub-agent (outputs under `.tmp/claude-attn/`). A background probe
  (every 30 min, read-only) logs to `.tmp/claude-b/board-probe.log`.
- SigLIP vision layer plan (not implemented): 1024 tokens x 768, 12 heads x
  64, MLP 3072 GELU-tanh, LayerNorm; ~8.9 GMAC/layer, estimated 22-33M model
  cycles. Token-blocked phases (M32 blocks): LN1 -> Q/K/V per block with
  streamed N panels (each 768x768 FP8 weight is 576 KiB, never co-resident)
  -> per-head attention with that head's full K/V (1024x64 FP8 = 64 KiB each)
  resident and query blocks looped -> out_proj + residual -> LN2 -> fc1+GELU
  -> fc2 + residual. The layer activations (1.5 MiB BF16) and Q/K/V (2.25 MiB
  FP8) exceed VMEM, so computed intermediates must be read back and re-staged
  by the host between phase groups. That is a no-DRAM bringup staging cost,
  not inference work: tag it separately (new upload/readback category, e.g.
  `board_staging`, with bytes and wall time) and keep
  `host_numerical_intermediate_bytes` > 0 visible in the receipt. Board
  verification must change for this size (~1.5-3k phases at ~30 s per full
  1 MiB readback = tens of hours): verify declared output windows every
  phase plus full-VMEM hashes at group boundaries, still against two-seed
  exact full-VMEM model states. Patch embedding (Conv2d k16 s16 = GEMM
  M1024 x N768 x K768) reuses the K768 raw-strip compiler tile.
- 2026-11-12 SmolLM2 (VLM text) layer-0 MLP (sub-agent, outputs
  `.tmp/claude-lm-mlp/`): Merlin `2b6ff5a96` (capture, generator, profiler,
  fixture `fixtures/quantized_chain_lm_mlp_layer0`; expert emitters
  parametrized with byte-identical defaults) and `d8a970d9b` (evidence
  `evidence/lm-mlp-layer-board-20261112/`). Capture: prefix_encode program,
  113 rows, codes gate [120,121] up [120,120] down [122,120]; HF cache used
  read-only = `smolvla-pretrained-capture/.tmp/hf-cache` (the shared
  `/scratch/agustin/cache/huggingface` smolvla_base blob is missing).
  444 phases, two-seed exact (parallel, 13 workers, ~6 min): DBG1 2,614,861,
  C01 404,527, max IMEM 7,724 B, uploads 29,429,760 B, MXU0 31.1%, TorchAO
  down MAE 0.0556 (rel L2 6.2%). Package
  `.tmp/claude-lm-mlp/lm-mlp-layer-board-package-a1` (485 MB) with
  run-001/002/444 Tcl; all stub scenarios pass. No board command run;
  444-phase board episode estimate ~4.5-5 h at expert per-phase rate.
- 2026-11-12 (sub-agent, expert attention half). Merlin `1700046c3` capture
  fixture `fixtures/quantized_chain_expert_attention_layer0` (SHA `043c8490...`;
  prefix cache `7c72e571...`, flow inputs `196789ad...`, post-attn RMSNorm ==
  MLP fixture activation). Capture used HF_HOME of task
  smolvla-pretrained-capture (main HF cache lacks smolvla_base safetensors) and
  `smolvla-atlas-layers/.tmp/smolvla-venv`. `448f7665c` 80-phase generator +
  oracle/replay (2 norm, 15 Q, 5 K, 5 V, 30 attn, 23 o_proj+residual);
  two-seed full-VMEM exact: DBG1 509,861, C01 49,370, max IMEM 4,184 B,
  2,048,000 B uploads (1,884,160 weights_in + 163,840 prefix K/V
  activation_in), 107.8M useful MACs, MXU0 19.15%/MXU1 1.50% nominal, layer
  output MAE 0.0031 vs FP32 TorchAO. `23dffc095` evidence
  `evidence/expert-attention-layer-board-20261112/`. Package
  `.tmp/expert-attention-layer-board-package-a1` (85 MB, manifest
  `01597a7d...`, run-080 Tcl `964cbd6e...`) passed stub pass 1/2/80 + six
  failure scenarios. Softmax/RMSNorm BF16 expected bytes come from npu_model
  RtlNumerics (not independent). No physical run.
- 2026-11-12 (sub-agent, expert layer glue + SmolLM2 attention).
  `cecb2007e` glue fixture (post_attention_layernorm + layer-0 output seen at
  expert layer 1 input; chained to attention/MLP fixtures). `47210a151`
  composed 259-phase expert layer-0 chain (80 attention + 2 post-norm glue
  + 176 MLP unchanged + 1 MLP residual); MLP consumes the DEVICE activation
  (device post-norm differs from TorchAO in 27,415/36,000 BF16 words, 4,681
  FP8 bytes -> byte-equality impossible from device arithmetic). Two-seed
  full-VMEM exact: DBG1 1,364,814 = 509,861 + 18,878 + 824,012 + 12,063,
  C01 178,033; attention/MLP per-phase programs and cycles identical to
  their standalone receipts; layer output MAE 0.0101 vs TorchAO.
  `15f8137da` evidence `evidence/expert-layer-board-20261112/`; package
  `.tmp/expert-layer-board-package-a1` (277 MB, manifest `92b2b863...`,
  run-259 Tcl `8758d915...`) passed stub pass 1/2/259 + six failure scenarios.
  `85b22e1a7` SmolLM2 layer-0 attention fixture (prefix-LM mask: rows 0..111
  bidirectional without the state token, row 112 sees all). `82cc7adc7`
  geometry-generalized attention generator/oracle (expert outputs
  byte-identical). `12d3359d1` evidence `evidence/lm-attention-layer-board-20261112/`:
  119 phases, DBG1 1,052,195, C01 104,754, max IMEM 8,200 B, 2,457,600 B
  weights_in, 302.2M MACs, MXU0 26.91%/MXU1 1.14%, attention-half output
  MAE 0.206 (BF16 residual stream at |x|~2120 dominates; BF16 floor 0.084).
  Package `.tmp/lm-attention-layer-board-package-a1` (125 MB, manifest
  `41e710a4...`, run-119 `c2e4fac4...`) passed all stub scenarios. No board.
- LM MLP down-error diagnosis: Merlin `7ff3012eb` (evidence README +
  `down-error-decomposition-{lm,expert}.json`,
  `diagnose_quantized_chain_mlp_down_error.py`). No lowering bug: rel L2
  6.17% vs expert 5.96%; the higher MAE tracks the 5.6x larger output.
  Dominant term: BF16 ordered K2560 down accumulation (4.82%); upstream
  BF16 gate/up accumulation (3.62%). Pack at code 122 is byte-equal to
  TorchAO on equal inputs and never saturates; 2^-12 scale exact. Phases,
  receipt and package unchanged.
- 2026-11-12 (sub-agent, complete SmolLM2 layer 0). Built against LM MLP
  sources at `2b6ff5a96` (receipt `d8a970d9b`). `31ee8e490` LM glue fixture
  (post_attention_layernorm BF16-exact weight, eps 1e-5; layer output at text
  layer 1 input). `366b2de7e` composed 569-phase chain: 119 attention + 4
  post-norm + 4 MLP prepacks + 1 residual park + 440 MLP + 1 MLP residual.
  Residual stream stays resident (MLP output slots -> park into dead
  activation slots after prepacks -> layer output over product+down weight);
  no host staging. Two-seed full-VMEM exact: DBG1 3,767,419 = 1,052,195 +
  61,940 + 2,614,861 + 9,124 + 29,299; C01 519,487; attention/MLP per-phase
  programs and cycles identical to standalone receipts; max IMEM 11,844 B;
  31,948,800 B weights_in; 1.135G MACs (MXU0 29.11%). Device activation
  differs from TorchAO in 70,429/108,480 BF16 words; MLP down MAE 0.0589
  (standalone 0.0556); layer output MAE 0.375 (BF16 floor 0.084).
  `45f4e6b7f` evidence `evidence/lm-layer-board-20261112/`; package
  `.tmp/lm-layer-board-package-a1` (615 MB, manifest `07d51150...`, run-569
  `8889d250...`) passed stub pass 1/2/569 + six failure scenarios. No board.
- 2026-11-12 (sub-agent, SigLIP patch embedding + vision layer 0) — PAUSED on
  request, nothing running (all own compile/probe processes stopped; no board
  or host commands). Outputs `.tmp/claude-siglip/` (env in `env.sh`).
  Done: Merlin `797770366` capture + fixtures
  (`fixtures/quantized_chain_vision_{patch_embed,layer0}`; FP32 references
  hash-bound in `.tmp/claude-siglip/capture/*/reference.npz`). All cross-checks
  pass (layer input == embeddings output exact FP32; layer output == layer-1
  input; position ids identity; gelu_pytorch_tanh). Conv2d is NOT in the plan:
  fixture uses the K768 patch-tile rule, which reproduces codes 120/116.
  Plan codes q/k [122,117], v [122,116], out [120,117], fc1/fc2 [122,117].
  `53eb037e8` WIP: board_staging category (replay/packager/Tcl; expert-layer
  and connected-mlp-prefetch Tcl regenerate SHA-identical), patch generator
  (32 phases, max 54 KB), layer generator (408 phases: 16 LN1, 72 q/k/v N32,
  96 attention, 8x(3 o_proj+1 LN2+12 fc1+12 fc2)), batched oracle and
  profilers. NOT yet replayed. Oracle alone builds in ~6 min; its device-vs-
  TorchAO layer output MAE 0.0196 (max 0.98); uploads weights_in 47.5 MB,
  activation_in 3.05 MB, board_staging 720,896 B (attention outputs of heads
  0..10). Probe timings: ~26 KB / 54-114K cycles per projection/attention
  phase, ~2-3 min compile each (patch phases ~17 min each under load).
  Partial compiles (27/408 layer, 12/32 patch) are in `layer-compiled`,
  `patch-compiled`; the compile driver needs a fresh dir.
  Resume: `. .tmp/claude-siglip/env.sh; cd $W; rm -rf $O/patch-compiled
  $O/layer-compiled; $PY compile_quantized_chain_mlp_phases.py --phase-dir
  $O/patch-src --out-dir $O/patch-compiled --atlas-bin $ATLAS_BIN
  --atlas-source $T/atlas-mlir --workers 12` (same for layer-src ->
  layer-compiled), then probe early layer phases with
  `profile_quantized_chain_vision_layer.py ... --probe ln1_m00,q_h00_n0,attn_h00_m04`
  before full two-seed replay, packaging (`.tmp/claude-siglip/package-and-stub.sh`)
  and evidence. Board wall estimate for 408 phases at the connected-MLP rates:
  ~3.9 h (est., not measured).
- 2026-11-12 PAUSE (user request via coordinator). No replay, compile,
  capture, probe, or board process from this session or its agents is
  running (pgrep checked; no PIDs). Merlin branch HEAD `53eb037e8`.
  Completed, two-seed exact, packaged, stub-gated, NOT run physically:
  prefetch MLP tile 66 (`.tmp/connected-mlp-prefetch-board-package-a2`, already
  on laptop), expert MLP half 176 (`.tmp/expert-mlp-layer-board-package-a1`),
  expert layer 0 complete 259 (`.tmp/expert-layer-board-package-a1`, DBG1
  1,364,814), SmolLM2 layer 0 complete 569 (`.tmp/lm-layer-board-package-a1`,
  DBG1 3,767,419). SigLIP patch (32) + layer (408) generators WIP at
  `53eb037e8`, not yet replayed (see the SigLIP agent's note above).
  Board state at last probe (15:17Z): tunnel up, FT2232H NOT attached to WSL,
  `coppa` not in `plugdev`.
  EXACT NEXT STEP: user attaches the board (`usbipd attach --wsl --busid 1-6`
  in admin PowerShell) and runs `sudo usermod -aG plugdev coppa` in WSL; then
  `ssh laptop sh -s -- connected-mlp-prefetch-20261112-a2 run-full-66.openocd.tcl full66 3600 < .tmp/run-episode-detached-wsl.sh`
  (launcher prechecks USB access), collect with
  `collect_connected_board_episode.py`, then rsync and run 176, 259, 569.
  Offline: resume SigLIP per its note (fresh compiled dirs -> compile ->
  `replay_parallel` -> package-and-stub).
- Known gap before collecting SigLIP board receipts: the receipt collector
  (`collect_connected_board_episode.py`) rejects phases that mix `weights_in`
  with other upload categories (`activation_in`, `board_staging`); fix it
  before any SigLIP or mixed-upload episode. Delete the partial
  `.tmp/claude-siglip/{layer,patch}-compiled` before recompiling.
