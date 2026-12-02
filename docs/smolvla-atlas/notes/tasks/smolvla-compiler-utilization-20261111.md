---
name: smolvla-compiler-utilization-20261111
project: merlin
agent: cx
branch: cx/smolvla-compiler-utilization-20261111
state: active
created: 2026-11-11T15:49:17
created_by: cli
edits: merlin,atlas-mlir,model2mlir
base: merlin=d56133b16,model2mlir=84e4c25,atlas-mlir=8ee175c
---

# smolvla-compiler-utilization-20261111

Goal:
Improve source-derived no-DRAM SmolVLA compiler schedules and measure useful
MXU/VPU work and overlap in the pinned npu-model, preserving exact output and
the 1 MiB VMEM / 64 KiB IMEM admission.

Current checkpoint: extend the existing Merlin `native-compile --application`
route to the pinned 302-site TorchAO full SmolVLA session. The first flow-step
capture now has 116 authenticated qlinear, 16 QK and 16 PV native calls.
Selected exact timestep and prefix-mask bytes specialize the captured fixed
session, then replayable constant folding removes runtime F64 timestep and
RoPE trigonometry. This is a source-value specialization for the synthetic
captured prompt; arbitrary runtime inputs remain unqualified. Full application
materialization, npu-model execution and full 1/10/1 coverage are still open.

Notes:
Source session: /scratch/agustin/merlin/tasks/smolvla-atlas-layers (committed
tips imported before edits: Merlin 1d5db3909, Atlas-MLIR e0fb6b648,
Model2MLIR 133ad9a508). Additional historical handoff:
/scratch/agustin/merlin/tasks/atlas-full-model-integration/.tmp/SESSION_HANDOFF_2026-11-10.md.
All generated build/model artifacts live in this task's .tmp; selected
source/compile/model receipts and binaries are committed under the Merlin
whole-model fixtures. No board or U250 run from this task.
Current source commits: Merlin `2d6d3d449`, Atlas-MLIR `e390a74`,
model2MLIR `05bdec5`; experiment artifacts and selected policies are in
`.tmp/worker-flow-attention-bias-split-v1`,
`.tmp/staged-flow-attention-bias-split-consttrig-v3`, and
`.tmp/flow-timestep-specialization-step0.json` /
`.tmp/flow-prefix-mask-specialization-v1.json`.

## 2026-11-12 Claude Code continuation (Track C, full compiler path)

Source session for this checkpoint: Codex handoff `.tmp/HANDOFF_2026-11-11.md`
(Merlin 2adb6f957, Atlas-MLIR d845f58, model2MLIR c842f35). No FPGA/board/
FireSim/queue action from this task.

New compiler passes/routes (all generic, guarded, tested):
- model2MLIR: patch Conv2d native view (exact receptive fields + one
  qlinear, separate pinned FP8 policy); native attention view admits
  unmasked F32 SDPA and drops provably all-true constant SDPA masks.
- Atlas adapter: preapplied manifest binds patch-conv sites to a separate
  policy digest; SDPA attention normalizes to native QK/PV.
- Atlas binding: NATIVE_PIPELINES follows CodegenOptions; kernel cycle
  profiling reaches every native image; program-size budget composes.
- Merlin: CodegenOptions.profile_kernel_cycles (--profile-kernel-cycles,
  manifest kernel_cycle_profile, verify refuses mismatch); exact constant
  bucketize folding; constant-index embedding -> affine gather (prep v4);
  unreachable parameter pruning + compacted payload
  (--application-parameters external-reachable, prep v5); finite input
  schedule lifting (--application-input-schedule, prep v6).

Prefix artifacts: policies `.tmp/prefix-attention-policy-v1.json`
(6325c8d6...), `.tmp/prefix-patch-conv-policy-v1.json` (96be2f75...),
loader `.tmp/smolvla_native_prefix_loader_v4.py`, worker
`.tmp/worker-prefix-native-v5` (model.mlir 9359b2a1..., capture ok,
opaque 0, 542 native calls), staged `.tmp/staged-prefix-native-v5c`,
compile attempts `.tmp/compile-prefix-native-v5-{a..f}` (see status files).

Diagnostics (quality only, not Atlas execution):
- `.tmp/prefix-quality-breakdown-v1.log`: prefix KV relative L2 vs original
  TorchAO eager: native Linear view with split bias 5.25%; + FP8 patch conv
  6.30%; + FP8 attention 6.86%. Most deviation already comes from the
  Linear-view/split-bias path (FP8 activation rounding flips), not the new
  patch/attention decisions.
- `.tmp/flow-source-trajectory-v1/`: original TorchAO 10-step flow
  trajectory; its timestep sequence equals the exact iterative F32 schedule
  in `.tmp/flow-timestep-specialization-bf16-v2.json` (final t = 0xb3a00000
  = -7.45e-8, not 0). Step-0 state f8d88e4a... = source_first_flow_sha256.
- `.tmp/execute_flow_session.py`: 10-step driver for a lifted flow
  application (real recurrent x_k, per-step lifted inputs from the
  artifact's source-preparation receipt). Decode is an exact full-extent
  slice ([1,50,32] -> [:, :50, :32]) i.e. identity on the final state.

Flow v7 (`.tmp/compile-flow-bf16-v7-lifted`, frozen sources Merlin
622ca1828 / Atlas 7827339, snapshot v24): same staged inputs and precision
policy as v6, `--application-input-schedule` for the timestep (lifted, not
step0-specialized) and `--application-parameters external-reachable`.
Interim publication: inputs arg808 KV, arg809 x_t, lifted op264r0 [1,50,720]
(time embedding) and op4075r0 [1] (next timestep); 1856 regions / 1968
segments as v6; parameters.bin 99,934,592 B, 269 ports, 533 pruned
(was 738,571,064 B / 802 ports).
Flow v7 RESULT: emitted + verified. status `.tmp/compile-flow-bf16-v7-lifted-status.json`;
manifest 230c72e5..., source-request da1be8db..., source-preparation
d1f9f81d... (schema v5 wrapping v6 lifting), parameters.bin 36c7c4ee...
(99,934,592 B). Lifted op4075r0 per-step bytes equal the source trajectory's
next timesteps exactly (incl. final 0xb3a00000). 1856 regions / 1968 programs.
Session run: `.tmp/execute-flow-v7-lifted-session-a` (expected to stop at the
root-owned finite-sentinel masked softmax, as v6 did at call 278).
Profiled variant compile: `.tmp/compile-flow-bf16-v7-lifted-profiled`.
NOTE: v6's functional run actually used `.tmp/worker-flow-attention-bias-split-bf16-v2/inputs.npz`
(KV in1 eacc9a7f..., the staged flow's own capture), not worker-flow-native-v7
(KV 7c72e571... = original TorchAO prefix output) as the old handoff command says.
Session b (worker-flow-native-v7 inputs) and v6 both stop at call 278/region_287
softmax with identical counts (288 launches, 27,847,481 instr, 2546 transfers).
Session c reruns v7 on the bf16-v2 inputs for a byte-level v6/v7 comparison.
Session c RESULT (`.tmp/execute-flow-v7-lifted-session-c/step0`): v7 (lifted timestep step-0
inputs from the receipt + 99.9 MB pruned payload) vs v6 (step0-specialized, 738.6 MB payload)
on the same bf16-v2 inputs: all 288 launch records (image SHA, instructions, final PC,
active memory before/after SHA) and all 2546 transfer SHAs byte-identical; both stop at
call 278 / region_287 finite-sentinel softmax (kernel_status 2), root-owned.

Prefix v5-g (frozen Merlin 622ca1828 / Atlas 98dcc98): planning + all 2623 region compiles
passed (2531 accelerator / 92 host, 2862 programs, 106 distinct images); inputs image
[1,3,512,512] f32, lang_tokens [1,48] i64, state [1,32] f32; outputs pad mask [1,113] and
KV [2,16,1,113,5,64]; reachable params 438,425,984 B / 521 ports (282 pruned of 736.8 MB).
Masks (image_mask, lang_masks) are source-value specialized (pinned all-true prompt).

## STATUS at usage-limit stop (2026-11-12)
Commits (task branch): Merlin c2d2fd251 profile option, 4b234c0cf bucketize fold,
605628c3f const-index embedding->gather, c6b6122c7+2ba9d5db2 reachable param pruning,
622ca1828 input schedule lifting, 393c63d2d broadcast predicate folding,
9f28a27f5 layout propagation (WIP, not yet run on a full model).
Atlas-MLIR ad7175b/a2df48d patch/SDPA manifests, 7827339 profile pipeline table,
98dcc98 output-sliced DMA layouts, 862930f profiled stream replay, 486dd8d
(cherry-pick of root 0aded2d select-keep masked softmax), 5fe5419 contraction
storage permutations + AtlasLayoutRules. model2MLIR efeaa3e/89694df/8a0e253.
Running at stop (left alone): prefix compile `.tmp/compile-prefix-native-v5-g`
(frozen Merlin 622ca1828 / Atlas 98dcc98; in publication/verification) and
profiled flow `.tmp/compile-flow-bf16-v7-lifted-profiled` (frozen Atlas 862930f).
Directive since: no host regions. Prefix v5 still uses policy host route
`embedding_lookup` (runtime token ids) — must be replaced by a device route.
EXACT NEXT STEP: rebuild native snapshot from Merlin 9f28a27f5, freeze Atlas
5fe5419, recompile flow (staged-flow-attention-bias-split-bf16-consttrig-v3 +
root policy key select_keep_masked_softmax, --application-input-schedule
timestep, --application-parameters external-reachable) and confirm the 32
identity transpose pairs + 16 V^T host transposes + 3 mask regions are gone;
then run `.tmp/execute_flow_session.py` (inputs worker-flow-attention-bias-split-bf16-v2,
PYTHONPATH must include the atlas root for `tools`) for 10 steps vs
`.tmp/flow-source-trajectory-v1`. Then prefix: device route for runtime-index
embedding, rerun with layout propagation + select-keep softmax.

## Resume 2026-11-12 (after usage reset)
- Cherry-picked root 0aded2d -> atlas-mlir 486dd8d. Flow policy `.tmp/flow-precision-selectkeep-v2.json`
  (root select_keep key + source_constant_math max_rounds 32 / element_budget 262144: the extra exact
  folding needs more rounds); staged `.tmp/staged-flow-selectkeep-v2`.
- Flow v8 `.tmp/compile-flow-v8` (frozen Atlas 5fe5419; Merlin 9f28a27f5 WITHOUT 393c63d2d mask folding,
  `.tmp/frozen-merlin-9f28a27f5-nomaskfold`, snapshot v25n): 1712 regions = 1709 Atlas + 3 host (the
  constant mask chain op309/op317/op318). All 48 host transposes gone via layout propagation;
  layout_device regions 771 -> 723; 16 remaining transposes are PV-output head merges, on device.
- With 393c63d2d the mask chain folds to constants, but root's select-keep recognizer
  (softmax_precision._lower_graph) requires the keep mask boundary to be an `input`, so planning fails
  ("source row-softmax entry has unaccounted inputs or computation"). Needs root: accept a constant keep mask.
- bf16-exact conversion audit (optimization agent's script) on v7: 180 conversion regions / 697 launches,
  420 launches on BF16-exact inputs.
- Representation folding: Merlin 520868409 (prep schema v8) + Atlas 67cd40f (AtlasRepresentationRules:
  unbiased prequantized contraction outputs are BF16-exact, emit bfloat16). Dry preparation of the flow:
  f32_to_bf16 nodes 180 -> 148 (the PV/qlinear-output movement chains). The remaining audited
  BF16-exact conversions (81 regions / 226 launches) come from BF16-policy pointwise regions
  (f32_mul etc. under bf16 pointwise policy); folding those needs the Atlas pointwise module to emit
  BF16 outputs and a rule declaring them narrowable — not done.
- Prefix runtime-index embedding on device: BLOCKED in the Atlas compiler IR. A device gather by
  runtime token id needs a virtual scalar load of the index, address arithmetic with a multiply
  (row bytes 3840) and a bounds-checked register-addressed DMA; the virtual IR has no scalar load
  (only machine `atlas.scalar_load`) and no `arith.muli` path, and the 189 MB F32 table exceeds the
  64 MiB per-launch I/O window (needs root's device-resident parameter ABI or a larger window).
- Flow v8 RESULT: `.tmp/compile-flow-v8` emitted+verified (1712 regions: 1709 Atlas, 3 host = constant
  mask chain; 1904 programs / 115 distinct). 10-step session running: `.tmp/execute-flow-v8-session`
  (functional ~64M instr per 10 min on this loaded host; root measured ~592M instr per step -> long run).
  Compare with `.tmp/compare_flow_session.py .tmp/execute-flow-v8-session .tmp/flow-source-trajectory-v1/trajectory.npz`.
- Merlin 3d24ce226: layout propagation composes reshape<->transpose/gather chains into one affine gather
  (probed exactly). Prefix dry plan with it pending (`.tmp/frozen-merlin-3d24ce226-nomaskfold`).
- Cherry-picked root 91d4be0 (constant keep mask) -> atlas-mlir b546467.
- Merlin 7c12d10a8/2fe376aed/8e451c93e: layout propagation composes whole movement chains (deepest exact
  affine ancestor, <=6), permutation sinking prioritized, vectorized probe; 4ee3daf38: exact folding inside
  constant-math preparation uses 4M elements/round (mask folding otherwise exhausted 32 rounds).
- Dry plans (frozen Merlin 8e451c93e, Atlas b546467, snapshot v28):
  FLOW 1333 regions, 0 host (layout_device 379, exact_float_device 148, select_keep_masked_softmax 16).
  PREFIX 2247 regions, 1 host: op2124r0 runtime-token embedding_lookup (blocked, see above).
- Flow v9 compile `.tmp/compile-flow-v9` launched (frozen 8e451c93e / b546467, snapshot v28).
- IMPORTANT correction: flow v8/v9 compiled permuted qk/pv operands through the counted device loop,
  which reads operands in logical order -> numerically invalid. v8 session and v9 compile were stopped.
  Atlas 175c10a now routes permuted-storage contractions to the K32 tile packer only (counted sizing
  returns k32_tiles/operand_storage_permutation; row planning refuses). Optimization agent: if the
  counted loop should take these, it must address operands through the storage permutation strides.
- Flow v10 `.tmp/compile-flow-v10` and prefix v7 `.tmp/compile-prefix-v7` compiling (frozen Merlin
  8e451c93e / Atlas 175c10a, snapshot v28).
- Atlas 38b5b36: publication replay admits the operand_storage_permutation K32 route (flow v10/prefix v7
  failed "unsupported quantized construction evidence" without it). Flow v11 / prefix v8 compiling
  (frozen Merlin 8e451c93e / Atlas 38b5b36, snapshot v28).
- FLOW v11 RESULT: `.tmp/compile-flow-v11` emitted + verified: 1333 regions, ALL accelerator (0 host),
  1528 programs / 121 distinct; params 99,934,592 B; inputs arg808 KV, arg809 x_t, lifted op264r0/op4075r0.
  bf16-exact conversion audit: 148 conversion regions / 553 launches (v7: 180 / 697); BF16-exact launches
  420 -> 276. 10-step session running: `.tmp/execute-flow-v11-session` (compare with
  `.tmp/compare_flow_session.py`).
- Imported optimization agent Atlas commits (583a0d1 c9cf811 624fe1d 89cd2e2 c68ac2e 589dedb 99b44cb 329f8ca
  96fc33c de9a495 a36633e 14bcda2 -> atlas-mlir fe632e1, clean). Tools copied from their build of the same
  C++ (`.tmp/atlas-pass-build-opt/bin`, atlas-opt 6991290d...). Flow v12 functional + profiled compiling
  (frozen Merlin 8e451c93e / Atlas fe632e1). Dry plan: 1333 regions, 0 host.
- NOTE: layout propagation absorbs the K head-split permutation and V^T into qk/pv code-operand storage,
  so all 32 attention contractions take the K32 tile route (v11: 116 counted + 32 k32_tiles). That bypasses
  14bcda2's batched blocked QK/PV route. Best fix (optimization agent's files): let counted/blocked MXU1 DMA
  address operands through the storage permutation (rhs [K,N] tiles via XLU byte transpose), then drop
  the k32 guard in quantized_loop_sizing.
- Partial absorption (Merlin d13bed80a, Atlas ed967a3): contractions absorb only a final-axes swap; head
  splits are materialized once on FP8 codes (aligned byte layouts). Flow dry plan: 1381 regions, 0 host
  (QK keep identity storage -> counted/blocked routes; PV absorbs the swap -> K32 tiles).
  v12 builds (full absorption) stopped; flow v13 functional + profiled compiling (frozen Merlin d13bed80a /
  Atlas ed967a3 = optimization imports + this, tools `.tmp/atlas-pass-build-opt/bin`, snapshot v29).
  Prefix v8 (Atlas 38b5b36) still compiling; v11 10-step session running.
- C00 pair markers (FireSim): Atlas 4e415cd (`profile-c00-markers`, 1 C00 read at entry + 1 before ECALL,
  no CSR writes, attr c00-pair-v1) + Merlin 3459b97dc (`--kernel-cycle-markers c00-pair-v1`). Tools built
  from my tree into `.tmp/atlas-tools-4e415cd` (NOTE: rebuilding `.tmp/atlas-pass-build` killed prefix v8,
  which used that dir). Profiled flow rebuilt as `.tmp/compile-flow-v13-profiled-c00` (snapshot v30);
  prefix v9 `.tmp/compile-prefix-v9` (same trees).

## PAUSED by user (2026-11-12) — status
All three repos clean and committed: Merlin 3459b97dc, Atlas-MLIR 4e415cd, model2MLIR 8a0e253 (branch
cx/smolvla-compiler-utilization-20261111). No push/merge.
Still-running background jobs (left alone; all write only inside this task's .tmp):
- flow v13 functional: PIDs 546746/546758 -> `.tmp/compile-flow-v13`, status `.tmp/compile-flow-v13-status.json`,
  log `.tmp/compile-flow-v13.log` (frozen Merlin d13bed80a, Atlas ed967a3, tools `.tmp/atlas-pass-build-opt/bin`, snapshot v29).
- flow v13 profiled (C00 pairs): PIDs 599344/599347 -> `.tmp/compile-flow-v13-profiled-c00` (+ -status.json/.log)
  (frozen Merlin 3459b97dc, Atlas 4e415cd, tools `.tmp/atlas-tools-4e415cd`, snapshot v30, `--kernel-cycle-markers c00-pair-v1`).
- prefix v9: PIDs 600052/600056 -> `.tmp/compile-prefix-v9` (+ status/log), same trees as profiled flow.
- flow v11 10-step functional session: PIDs 464436/464437/464487 -> `.tmp/execute-flow-v11-session`
  (log `.tmp/execute-flow-v11-session.log`; step0 in progress). v11 uses K32 for all attention (pre partial absorption).
EXACT NEXT STEP on resume:
1. Check the three status files. If flow v13 emitted: confirm 0 host regions (`manifest.json` placements), run
   `.tmp/execute_flow_session.py --application .tmp/compile-flow-v13 --inputs .tmp/worker-flow-attention-bias-split-bf16-v2/inputs.npz`
   (PYTHONPATH must include the frozen Atlas root for `tools`; see the v11 command in shell history/TASK.md), then
   `.tmp/compare_flow_session.py <run> .tmp/flow-source-trajectory-v1/trajectory.npz`. Kill the v11 session if v13 runs.
2. Verify the profiled package has exactly 2 C00 reads per image and no DBG writes (grep physical-program.json), hand to FireSim.
3. Prefix: expected 1 host region (runtime-token embedding_lookup). Needs Atlas virtual-IR support for a
   data-dependent row gather (virtual scalar load + address multiply + bounds-checked register DMA) and a
   parameter window >= 189 MB (or root's device-resident parameter ABI) — not started.
4. Representation folding for BF16-policy pointwise outputs (81 regions / 226 bf16-exact launches): needs
   Atlas pointwise/C-wrapper to emit BF16 (root owns the C runtime ABI) + an AtlasRepresentationRules entry.
5. Optimization agent: counted/blocked MXU1 should address PV rhs with the absorbed final-axes swap
   (storage permutation strides / XLU tile transpose), then drop the k32 guard in quantized_loop_sizing.
- v11 session STEP 0 EXECUTED (functional npu_model, no errors): 12,106 Atlas launches, 465,718,836
  instructions, host->device 474,315,840 B, device->host 167,872,704 B; output x_1 sha 844a3297...;
  vs source TorchAO step-0 state: rel RMS 0.614%, MAE 0.00418, max abs 0.0376
  (`.tmp/execute-flow-v11-session/quality-vs-source.json`). Steps 1-9 continue in the same job.
- v11 10-STEP SESSION COMPLETE (functional npu_model, no errors): actions `.tmp/execute-flow-v11-session/actions.npy`
  (session.json has per-step state SHAs). Per-step rel RMS vs `.tmp/flow-source-trajectory-v1` grows from 0.61%
  (step 0) to 11.5% (step 9). CAVEAT: that reference is the original TorchAO session (prefix KV 7c72e571...), while
  the run used the staged flow's capture inputs (prefix KV eacc9a7f..., native split-bias view), so the drift mixes
  KV-input difference with FP8/BF16 recurrence error. Next: rerun the source flow trajectory from the bf16-v2
  KV/x0 inputs (and/or run the session with worker-flow-native-v7 inputs) for an apples-to-apples comparison.

## Resume 2 (user approved) — step 1 like-for-like quality
- Source F32 trajectory from the session's own inputs (bf16-v2: KV eacc9a7f, x0 f9eb7bd7):
  `.tmp/flow-source-trajectory-bf16v2` (script `.tmp/flow_source_trajectory_from.py`).
- Native-view source (the exact FP8 Linear + FP8 attention + split-bias graph the compiler consumed, eager F32):
  `.tmp/flow-native-view-trajectory-bf16v2` (`.tmp/flow_native_view_trajectory.py`).
- v11 rel RMS per step vs like-for-like TorchAO: 0.57 1.38 2.56 3.98 5.40 6.55 7.62 8.22 8.58 9.76 %.
  Input effect (TorchAO KV vs bf16-v2 KV, both TorchAO F32): 0.34 ... 4.07 %.
  Native view vs TorchAO (FP8 attention + split-bias decision): 0.30 0.53 0.77 1.00 1.24 1.54 1.95 2.43 3.43 6.13 %.
  v11 vs native view (Atlas BF16 arithmetic policies + FP8 device numerics): 0.56 1.36 2.49 3.91 5.34 6.52 7.55 8.09 8.19 8.33 %.
  => step-9 error is real accumulation, dominated by Atlas BF16 arithmetic (~0.5-1.4% velocity error per step).
  `.tmp/execute-flow-v11-session/quality-decomposition.json`.
- v13 functional / v13 profiled (c00-pair-v1) / prefix v9 all EMITTED: flow 1381 regions all Atlas (0 host),
  1560 programs/126 distinct; QK counted (132 counted incl. 116 linears), PV 16 k32_tiles; profiled package:
  2118 image files, every one exactly 2 C00 reads and no DBG writes. Prefix v9: 2328 regions, 1 host
  (region_1212 = runtime-token embedding_lookup), 2634 programs, params 438,425,984 B.
- v13 10-step session started: `.tmp/execute-flow-v13-session`.

## Step 3: prefix device embedding (2026-11-12)
- Atlas 99931ae: `embedding_device` route. Runtime ids are DMAed into a slot, read with scalar slot loads, and bounded
  by a masked select (proof only). Each row is copied by register-addressed 2 KiB DMA from the resident table range
  [0xF4B00000, +189,235,200), which the residency agent accepted provisionally. The range is declared as
  `bind_resident_inputs` (node/address/bytes/encoding). C admission refuses ids outside [0, rows) before any write.
  Until the residency bind hook lands, the region uploads the table on every invocation (189 MB H->D per prefix call).
  Address proofs (live and captured) now admit bounded scalar << k, k >= 5, as aligned DMA offsets.
  Tests: atlas-mlir/test/test_embedding_device.py. npu_model byte-exact; f32 [1000,960] x 48 ids = 283,762 cycles.
- Atlas 13b501c = cherry-pick of the optimization agent's 5ac40fe (representation rules v2: F32 add/sub/mul BF16-exact).

## Builds v14 / prefix v10 (reproducible recipe)
Trees: frozen Merlin `.tmp/frozen-merlin-3459b97dc` (git archive of 3459b97dc src + merlin/runtime; includes fold
520868409), frozen Atlas `.tmp/frozen-atlas-13b501c` (git archive 13b501c + copied *.egg-info), tools
`.tmp/atlas-tools-13b501c` (atlas-opt/atlas-emit built from 13b501c), snapshot `.tmp/native-snapshot-flow-v30`.
Wrapper with all env vars and fixed flags: `.tmp/build-v14.sh <out-name> <stage> [extra args]`.
- Flow v14 functional: `.tmp/build-v14.sh compile-flow-v14 .tmp/staged-flow-selectkeep-v2
  --application-input-schedule .tmp/flow-timestep-specialization-bf16-v2.json
  --application-input-specialization .tmp/flow-prefix-mask-specialization-bf16-v2.json`
- Flow v14 profiled: the same, out `compile-flow-v14-profiled-c00`, plus `--profile-kernel-cycles --kernel-cycle-markers c00-pair-v1`.
- Prefix v10: `.tmp/build-v14.sh compile-prefix-v10 .tmp/staged-prefix-native-v5d
  --application-input-specialization .tmp/prefix-mask-specialization-v5d-image_mask.json
  --application-input-specialization .tmp/prefix-mask-specialization-v5d-lang_masks.json`
Input files (sha256 prefix): timestep schedule 3fe20f0ab9ca4244, flow mask spec c9d97ffb8dd13fbc, prefix
image_mask spec a86226455006a58e, lang_masks spec 1c22bc7ff30eea6b, flow stage precision policy 1deb455cb8dada0e.
These schedule/specialization files are bound to the source: they carry the source digest and are checked against it.
Status: `.tmp/<out>-status.json`, log: `.tmp/<out>.log`.
- Atlas 143c62d: embedding plan publishes input_addresses/input_payload_bytes (ids + resident table), so the model
  runtime bounds and audits the full footprint. Prefix v10 was restarted on frozen Atlas `.tmp/frozen-atlas-143c62d`
  (wrapper `.tmp/build-v10p.sh`, same flags as build-v14.sh). Flow v14 keeps 13b501c, whose flow code is identical.
- Embedding probe app (nn.Embedding 49280x960, 48 i64 tokens): capture `.tmp/worker-embedding-probe-v1`, compile
  `.tmp/compile-embedding-probe-v1`, contains 1 embedding_device region. npu_model run through the generated C package
  (`.tmp/execute-embedding-probe-v1`): 1 launch, 4,894 instructions, H->D 189,235,584 B (table + ids), D->H 184,320 B,
  bit-exact. An out-of-range id (49280) is refused with status -3 before any transfer or launch.
- Runner `.tmp/execute_native_application_v3.py`: uniform-f32 ABI, no-parameter apps, i64 inputs, device memory
  sized from the plan footprints (1.75 GB when the resident table is present).
- Step 4 decode: recaptured as lerobot _get_action_chunk unpad x[:, :50, :6] (coordinator: provisional, confirming
  with the user). Loader `.tmp/smolvla_action_decode_loader_v1.py`, compile `.tmp/compile-decode-v1` (1 layout_device
  region, 10 launches). Run `.tmp/execute-decode-v1`: 5,150 instructions, H->D 6,400 B, D->H 1,200 B, bit-exact.
- Step 5 driver: `.tmp/execute_e2e.py` (prefix -> flow session -> decode). It checks the compile-time specializations
  against runtime values and records the [1,50,32] final state alongside the decoded actions.
- Reference error vs the FP32 session goldens (stages/flow_denoise/session_goldens.npz), per step: TorchAO FP8 source
  trajectory v1 0.58..4.08 % (decoded 6-dim 3.81 %); bf16v2 KV 0.60..3.94 %; native view 0.61..6.77 %.
- Bind-time table residency: Atlas d39b5c3 merges root 83b18b9; the tile_io_c conflict was resolved by keeping both
  output_dtype and the residency port accounting. Merlin 2fc9d8236 merges root 971650a9d; its residency, byte-view and
  device-parameter policies are opt-in and left off. Atlas 85ed7cb: embedding_device uses device_memory.EMBEDDING_*,
  and its dispatch no longer writes the table. Probe v2 (`.tmp/execute-embedding-probe-v2`): the 189,235,200 B table
  is written once at bind; each invocation moves 384 B in and 184,320 B out in 1 launch; bit-exact.
- g11 trees: `.tmp/build-g11.sh` (frozen Merlin 2fc9d8236, frozen Atlas 85ed7cb, snapshot v31,
  tools atlas-tools-13b501c). Prefix v11: `.tmp/build-g11.sh compile-prefix-v11 .tmp/staged-prefix-native-v5d
  --application-input-specialization .tmp/prefix-mask-specialization-v5d-image_mask.json
  --application-input-specialization .tmp/prefix-mask-specialization-v5d-lang_masks.json`.
  Prefix v10 (`.tmp/build-v10p.sh`, per-invocation upload) is still running as a fallback. Its profiled build was stopped.
- Atlas 441806b = cherry-pick of the optimization agent's c0c0b12 (pointwise_quantize_chain, opt-in via
  ATLAS_POINTWISE_QUANTIZE_CHAIN=1). The application.py conflict with the residency merge was resolved by keeping
  both sides. To be enabled in the step-6 optimized build. Their suggestion: CSE the identical q/k/v and gate/up
  static quantizers (exp -6).
- Coordinator 2026-11-12: the user CONFIRMED decode = [1,50,6] (LeRobot); keep recording the [1,50,32] state hash.
  FireSim usable DRAM is 0x8000_0000-0x1_7FFF_FFFF (aliases mod 4 GiB above that); the table at 0xF4B00000 is inside it.
  Keep every device buffer below 0x1_8000_0000. New item after step 5: graph-level CSE of identical quantize_act ops
  (q/k/v and gate/up, same producer and static_exp -6). Prove equality; refuse otherwise.
- Value numbering (CSE), to be used from the step-6 build: Merlin a83e449a4 (`value_numbering.py`, preparation schema v9,
  adapter `value_numbering_rules`) and Atlas e4705df (`AtlasValueRules`: static quantize_act codes/exponent and
  f32_to_bf16). Dry plan on the flow source: -32 f32_to_bf16, -32 quantizer pairs (activation_quantize_device
  180 -> 148), 1252 regions, 0 host. The prefix source would lose 70 + 70.
- Atlas daf6670 = cherry-pick of fb3fbba (pointwise_vmem_chain, same ATLAS_POINTWISE_QUANTIZE_CHAIN=1 switch).
  The application.py conflict was resolved by keeping both sides. Step-6 optimized build = value numbering + both
  chain routes + byte views + FP8 weights at bind + device residency. Step 5 stays the unoptimized baseline.
- Step-6 inputs prepared. Policies `.tmp/{flow,prefix,decode}-precision-opt-v1.json` = the step-5 policies plus
  application_buffers device-resident-v1, byte_views byte-range-views-v1 and device_parameters fp8-weights-at-bind-v1.
  Stages: `.tmp/staged-{flow,prefix,decode}-opt-v1`. Dry plan of the optimized flow (live trees, chain switch on):
  1071 regions (byte_view 242, layout_device 185, already_quantized 148, pointwise 117, activation_quantize 98,
  pointwise_math 83, vmem_chain 82, exact_float 50, reduction 33, quantize_chain 17, select_keep 16), 0 host.
- v13 session step 0: bit-identical to v11 (sha 844a3297...), 0.570 % vs the like-for-like source. 7,370 launches
  (v11 12,106), 221,689,563 instructions (v11 465,718,836), H->D 468,083,776 B, D->H 167,964,928 B. About 50 min per step.
- DECISION (coordinator priority): stopped the v13 10-step session during step 1. Step 0 bit-identical to v11 is the
  evidence; CPU goes to prefix v11, flow v14, the e2e chain and the step-6 build.
- Step-6 builds launched (`.tmp/build-opt.sh`: frozen Merlin a83e449a4, frozen Atlas daf6670, snapshot v32, tools
  atlas-tools-13b501c, ATLAS_POINTWISE_QUANTIZE_CHAIN=1, stages *-opt-v1): compile-flow-opt-v1(+-profiled-c00) and
  compile-prefix-opt-v1(+-profiled-c00) are running. compile-decode-opt-v1 and its profiled build are emitted.
  Decode-opt on npu_model: 10 launches, 5,150 instructions, bit-exact (unchanged; no residency edge inside decode).
- Hotspot analysis (coordinator item, to implement after step 5): ea3fa0514a32 is the shared exact_float f32->bf16
  chunk program; 405 launches per step. The largest share, 128 launches, comes from K/V
  concat(prefix [1,113,5,64] from arg808, suffix [1,50,5,64]) -> GQA gather -> reshape -> f32_to_bf16 -> quantize ->
  transpose -> qk/pv, which re-converts the 113 prefix rows every step. 16 more launches are fully invariant
  (reshape [1,113,320]). The whole arg808-invariant subgraph is 224 nodes per step (16 qlinear K/V projections,
  32 quantizer outputs, 16 conversions, 48 gathers, 64 reshapes). Plan: (a) concat sinking through distributive ops
  when the operands differ in variance; (b) session-invariant hoisting into a once-per-inference flow preamble
  application plus a per-step application, verified by exact recomposition; (c) a BF16 prefix-KV stage contract
  only if BF16-exactness is proven.
- Session hoisting (b), Merlin pass `session_hoisting.py`, preparation schema v10, CLI `--application-session-invariant arg808
  --application-session-part {preamble,step}`. Dry plan of the flow (live trees, value numbering on): preamble 192 regions
  (layout_device 128, activation_quantize 32, exact_float 16, already_quantized 16), once per inference; step 1060 regions
  (was 1252), 0 host. FRONTIER (preamble outputs = step inputs appended to the step ABI in this order;
  48 buffers, 4,049,984 B in total; candidates to keep device-resident across the 10 steps):
    op5r0: f32 [1, 113, 5, 64] 144640 B
    op11r0: f32 [1, 113, 5, 64] 144640 B
    op29r0: f32 [1, 113, 5, 64] 144640 B
    op35r0: f32 [1, 113, 5, 64] 144640 B
    op53r0: f32 [1, 113, 5, 64] 144640 B
    op59r0: f32 [1, 113, 5, 64] 144640 B
    op77r0: f32 [1, 113, 5, 64] 144640 B
    op83r0: f32 [1, 113, 5, 64] 144640 B
    op101r0: f32 [1, 113, 5, 64] 144640 B
    op107r0: f32 [1, 113, 5, 64] 144640 B
    op125r0: f32 [1, 113, 5, 64] 144640 B
    op131r0: f32 [1, 113, 5, 64] 144640 B
    op149r0: f32 [1, 113, 5, 64] 144640 B
    op155r0: f32 [1, 113, 5, 64] 144640 B
    op173r0: f32 [1, 113, 5, 64] 144640 B
    op179r0: f32 [1, 113, 5, 64] 144640 B
    op707r1: i32 [] 4 B
    op707r0_lp11_lp12: i8 [1, 15, 113, 64] 108480 B
    op744r1: i32 [] 4 B
    op744r0_lp17_lp18: i8 [1, 15, 113, 64] 108480 B
    op1170r1: i32 [] 4 B
    op1170r0_lp29_lp30: i8 [1, 15, 113, 64] 108480 B
    op1207r1: i32 [] 4 B
    op1207r0_lp35_lp36: i8 [1, 15, 113, 64] 108480 B
    op1633r1: i32 [] 4 B
    op1633r0_lp47_lp48: i8 [1, 15, 113, 64] 108480 B
    op1670r1: i32 [] 4 B
    op1670r0_lp53_lp54: i8 [1, 15, 113, 64] 108480 B
    op2096r1: i32 [] 4 B
    op2096r0_lp65_lp66: i8 [1, 15, 113, 64] 108480 B
    op2133r1: i32 [] 4 B
    op2133r0_lp71_lp72: i8 [1, 15, 113, 64] 108480 B
    op2559r1: i32 [] 4 B
    op2559r0_lp83_lp84: i8 [1, 15, 113, 64] 108480 B
    op2596r1: i32 [] 4 B
    op2596r0_lp89_lp90: i8 [1, 15, 113, 64] 108480 B
    op3022r1: i32 [] 4 B
    op3022r0_lp101_lp102: i8 [1, 15, 113, 64] 108480 B
    op3059r1: i32 [] 4 B
    op3059r0_lp107_lp108: i8 [1, 15, 113, 64] 108480 B
    op3485r1: i32 [] 4 B
    op3485r0_lp119_lp120: i8 [1, 15, 113, 64] 108480 B
    op3522r1: i32 [] 4 B
    op3522r0_lp125_lp126: i8 [1, 15, 113, 64] 108480 B
    op3948r1: i32 [] 4 B
    op3948r0_lp137_lp138: i8 [1, 15, 113, 64] 108480 B
    op3985r1: i32 [] 4 B
    op3985r0_lp143_lp144: i8 [1, 15, 113, 64] 108480 B
  Source: `.tmp/session-frontier-flow.json` (script `.tmp/session_frontier.py`).
- Flow v14 EMITTED (functional + profiled): 1284 regions, all accelerator (v13 1381); exact_float_device 50 (v13 148);
  1365 programs / 125 distinct; params 99,934,592 B. Profiled: all 1924 images have 2 C00 reads + the standard
  completion CSR write only. Paths were sent to the optimization agent a253e54c618bb13a5.
- Concat sinking (a): Merlin 00777bfe9 (inside session hoisting; rules.distributive) + Atlas f4a540b (value rules v2:
  f32_to_bf16 distributive; static quantizer codes stop the sink because a slice would need its own exponent).
  Dry plan: preamble 240 regions, step 1044 (hoisting only: 1060), 0 host. The 16 self-attention K/V conversions now run
  on the 50 suffix rows per step instead of 163. FRONTIER v2 (replaces the list above): 48 buffers, 5,207,104 B: 16 bf16 [1,113,15,64] 216,960 B (feed the per-step concat, then quantize; layout_device input),
  16 i8 [1,15,113,64] 108,480 B (cross-attention RHS codes; covered by root session_inputs 5258cff), 16 i32 exponents.
  Ids in order: `.tmp/session-frontier-flow-v2.json`.
- Step-6 v2 (replaces the flow-opt-v1 builds, which were stopped): `.tmp/build-opt2.sh` (frozen Merlin 00777bfe9 =
  value numbering + session hoisting + concat sinking; frozen Atlas 55d00a0 = + chains + root session_inputs 5258cff;
  snapshot v33; chain switch on). Flow preamble: stage staged-flow-opt-v1 + `--application-session-invariant arg808
  --application-session-part preamble`. Flow step: stage staged-flow-opt-v2-step (policy flow-precision-opt-v2-step.json
  = opt-v1 + session_inputs = the 32 RHS frontier ids) + `--application-session-part step`. Both functional and
  profiled (c00) builds are running. Dry plan of the step: 863 regions (130 byte views), 0 host. Runner v3 calls
  bind_session; e2e driver `--flow-preamble`, flow session driver `.tmp/execute_flow_session_v2.py --fixed-inputs`.
  prefix-opt-v1 and decode-opt-v1 are unchanged.
- Coordinator decisions: only f32_to_bf16 is distributive (stop before the static quantizer: confirmed). Keep the GQA
  expand in the preamble with the bf16 frontier (flow steps are DRAM-bound). The residency agent was asked to extend
  session_inputs to layout_device inputs (the 16 bf16 frontier slices). Later idea: absorb the GQA expand into QK/PV
  operand addressing. Priority: step-5 baseline as soon as prefix v11 emits, then opt-v2.
- Atlas f1e45f7 = merge of root 10cfab9 (session_inputs on layout_device operands). The flow step was rebuilt as v3:
  `.tmp/build-opt3.sh` (frozen Atlas f1e45f7, otherwise as opt2), stage staged-flow-opt-v3-step (policy
  flow-precision-opt-v3-step.json, session_inputs = all 48 frontier ids). compile-flow-opt-v3-step(+profiled) are
  running; the opt-v2-step builds were stopped. The preamble stays opt-v2 (identical source split).
  Dry plan of the v3 step: 863 regions, 0 host.
- Atlas 6ab32fb = cherry-pick of the optimization agent's 4836a71 (one constant-fold memo per DMA address proof;
  compile-time only, byte-identical output). Tools `.tmp/atlas-tools-6ab32fb`, frozen Atlas `.tmp/frozen-atlas-6ab32fb`,
  wrapper `.tmp/build-opt4.sh` for every new build. Running builds were not restarted.
- STEP 3 DONE: prefix v11 EMITTED, 2136 regions, all accelerator, 0 host (v9 had 2328, 1 host); 2251 programs / 104
  distinct; params 438,425,984 B; embedding_device region_1127 (table bound once); device memory map published.
  Prefix v10 also emitted (per-invocation upload variant).
- Opt flow emitted: opt-v2 preamble 240 regions (128 accelerator + 112 views), 1 input, 48 outputs. opt-v3 step 863
  regions (733 + 130 views), 864 programs / 250 distinct, bind_session present, session_inputs 32 of 48 (the 8
  pv_matmul RHS pairs are not covered; reported to the residency agent).
- STEP 5 baseline running: `.tmp/run-e2e-baseline-v1.sh` -> `.tmp/e2e-baseline-v1` (log `.tmp/e2e-baseline-v1.log`).
- Agent IDs changed: residency is now a5a5c7a2b4f139c8d (sent the PV RHS session-input request there); optimization
  is now a992de6c0934b06c1.
- PV gap analysis: the 16 PV regions decline the counted route (operand_storage_permutation, RHS final-axes swap)
  and take bounded_k32_tile_dispatch (240-360 launches each), which ignores the session placement. Tried
  materializing the swap in the preamble: Merlin mechanism committed (5th session_hoisting commit, inert unless
  the target declares rules.operand_storage), but the ragged i8 [1,15,113,64] transpose has no device route (scalar
  program > 32k words; XLU needs %32), so the Atlas rule was not committed. Asked the optimization agent
  (a992de6c0934b06c1) to admit the counted route with an RHS-only permutation (packer reads through it).
- Optimization agent queued the PV counted route for RHS-only permutations, after (1) the atlas-opt compile fix and (2) the fused FP8 epilogue; proof is two seeds exact vs K32 on the 15-head PV shapes.
- Budget mode: the optimized chain is queued behind the baseline (.tmp/run-e2e-opt-v1.sh -> .tmp/e2e-opt-v1).
- Optimization agent landed 91f144c (PV counted route for RHS final-axes swap, default on; region_150 K32 240 -> 1 launch, bit-exact on 2 seeds) and e2bfdc8 (timing graph speedup). Not imported yet (budget mode); import for the next opt step rebuild.
- STEP 5 baseline BLOCKED in the prefix: npu_model ran 38,655 launches / 118 regions, then region_142 (kind softmax,
  vision attention scores [1,12,1024,1024], f32_mul -> softmax -> f32_div) refused with an input-domain status
  (application -3, kernel_status 2). The softmax boundary admits BF16 codes [1024,17152] (|x| in [2^-119, 128])
  plus zeros, so the scores are presumably outside that range. Root owns the softmax route/precision files. The
  queued optimized chain was cancelled because it would hit the same refusal.
- Root is fixing region_142 (SigLIP layer 1: 3 of 12,288 rows have span 83.3 > 80) with the new policy bf16-row-relative-clamped-tail-pad32-v1. When the commits arrive: merge them + e2bfdc8 + 91f144c, rebuild prefix v12 only, rerun the e2e baseline. Idle until then.
- Merged root softmax fix (Merlin b31fc8e22, Atlas d774e80) + e2bfdc8 + 91f144c (Atlas 4072ebe; quantized_loop_c conflict resolved by keeping the residency rhs_packing with the permuted b_at read). Prefix v12 compiling (.tmp/build-g12.sh, snapshot v34); e2e baseline v2 queued (.tmp/run-e2e-baseline-v2.sh -> .tmp/e2e-baseline-v2).
