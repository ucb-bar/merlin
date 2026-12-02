# Atlas full-model bringup handoff — 2026-11-10

## Objective and user constraints

Continue the Atlas full-model compilation route for Gemma 2 2B and π₀.₅, starting from Nicolas Reed's work and preserving his commits. The user wants source-derived and observed model decomposition; Atlas lowering and fusion explained precisely; native FP8/BF16 quantization, including TorchAO; representative power-of-two shape ablations; measured latency, MXU0/MXU1/VPU activity, DMA traffic, and honest utilization denominators. Distinguish a compiled kernel, a compiled application, and an executed full model. The user explicitly said **do not push** and requested no PR comments. Do not merge or publish without new authorization.

Workspace rule: work only in `/scratch/agustin/merlin/tasks/atlas-full-model-integration/`; edit only its worktree repos. Put temporary outputs in its `.tmp/`. Do not create worktrees, clone existing repos, stash, or clean old checkouts. `TASK.md` records the source session. The skill `handoff` asks for OS temporary storage, but the user's workspace rule requires task `.tmp/`; this file follows the user's rule.

## Current local state

- `atlas-mlir`: branch `codex/atlas-full-model-integration`, clean, HEAD `afe008f`, 12 commits ahead of `origin/handwritten-implementation` at the last status check. This branch includes earlier semantic compiler work and later local fixes. `afe008f` fixes guarded DMA loop induction values being hidden by scalar spilling in optimized compilation. It adds a focused test. No push.
- `merlin`: same task branch, clean, HEAD `047b58359`, 183 ahead / 4 behind `origin/main` at the last status check. Its latest commits retain selected-scale π₀.₅ projection measurements, lowering audit, and reproducible figure. No push.
- `model2mlir`: same task branch, clean, HEAD `2e7f5c9`, 5 ahead of `origin/main`. It has native Atlas E8M0/TorchAO FP8 linear capture support. No push.
- [PR merge audit](../merlin/examples/atlas/whole-model/PR_MERGE_READINESS_2026-11-06.md) is a dated read-only assessment, **not current GitHub state**. It explains Merlin #61 and atlas-mlir #26 targets, Nicolas's history, local CI issues, and the split of model-specific code into Merlin. Recheck PR heads/checks before making any current merge-readiness claim. Earlier user asked about #55 too; #61 is the subsequent relocation PR discussed in this audit.

## Evidence retained in the repos

- [Whole-model README](../merlin/examples/atlas/whole-model/README.md) indexes the scripts, source contracts, limitations, and measurement reports.
- [Shape contracts](../merlin/examples/atlas/whole-model/shape_contracts.json), [decomposition generator](../merlin/examples/atlas/whole-model/decompose_shapes.py), and [coverage matrix](../merlin/examples/atlas/whole-model/shape_coverage_matrix.py) establish model/phase/operator demand. The source plan is structural, not execution evidence.
- [Latency/utilization status](../merlin/examples/atlas/whole-model/LATENCY_UTILIZATION_STATUS.md) gives layer and operand counts, measured bodies and full projections, memory model, and formulas. All 122 layer/phase latency and utilization fields remain null. Report per-unit activity and useful FLOPs/peak separately from resource-bound utilization.
- [Quantization gap](../merlin/examples/atlas/whole-model/APPLICATION_QUANTIZATION_GAP.md) distinguishes Atlas-format boundaries from a TorchAO-quantized full model. Model2MLIR's TorchAO FP8 linear transform and a real π₀.₅ Q capture were verified, but the full expert graph is not transformed/linked through that route; Merlin currently rejects an unfused `aten.clamp.default` in the pack sequence. This is the next graph integration gap.
- [Selected π₀.₅ projections](../merlin/examples/atlas/whole-model/evidence/pi05_selected_projections.md), its [CSV](../merlin/examples/atlas/whole-model/evidence/pi05_selected_projections.csv), [plot](../merlin/examples/atlas/whole-model/evidence/pi05_selected_projections.pdf), and [lowering audit](../merlin/examples/atlas/whole-model/evidence/pi05-selected-lowering-audit.csv) retain measured projection evidence and unit accounting. Earlier receipts and [shape sweeps](../merlin/examples/atlas/whole-model/MEASURED_SHAPE_SWEEP.md) have their own contracts; do not mix them with the selected application.
- [Meeting brief](../merlin/examples/atlas/whole-model/MEETING_BRIEF_2026-11-06.md) and [measurement plan](../merlin/examples/atlas/whole-model/BRINGUP_MEASUREMENTS.md) cover the presentation and next experiments. The prior slide deck was in task `.tmp/` and is currently absent; do not claim that a deck file is available without checking.

## Most recent compiler step

The prior turn ran the one-expert π₀.₅ semantic application through Merlin with `ATLAS_NATIVE_PIPELINE=optimized`, the +3/+11 contraction scale pair, finite guarded additive mask, balanced masked softmax, 64 MiB device IO window, and 8 GiB symbolic host arena. It emitted a **diagnostic** application with 48 Atlas programs, 149 regions (48 accelerator, 101 host), 29 affine-view rewrites, and 30 removed dead computations. Forty-seven segment manifests recorded optimized lowering with mandatory semantic qualification; the row-loop segment recorded optimized lowering but had no separate mandatory qualification field. The selected plan had unresolved application costs. `model_execution=false` and `numerical_qualification=false`: no full-layer latency or quality result follows.

The first attempt failed at region 094 because optimized scalar spilling converted the guarded DMA loop counter/address block arguments to VMEM loads, hiding them from `provenI32AddressSpan`. `afe008f` protects the actual DMA pointer block arguments and guard counter during demotion, while allowing unrelated scalar spilling. After rebuilding `atlas-opt`, the isolated spill/compile reproducer passed; 34 bounded-address/spill tests and 27 compile/schedule tests passed. The full optimized diagnostic compile then emitted the 48 programs twice with identical binary hashes. These runtime artifacts lived under task `.tmp/pi05-global311-optimized-application-v3/v4` and **are now absent**, likely due task temporary cleanup. Rebuild a current snapshot and rerun before citing artifact hashes or trying execution. The code and regression remain committed.

An earlier direct recompilation of a saved π₀.₅ gate first-panel virtual program under optimized scheduling reported warm `npu_model` cycles 579,880 → 558,075 (3.76%), with unchanged 655,360 B loads and 20,480 B stores and byte-identical output. This was **one program**, not an optimized application or layer. Its temporary comparison receipt is also currently absent; treat the figures as session notes until regenerated.

## Critical next steps

1. Rebuild and rerun the optimized semantic application with retained inputs and a fresh task-local snapshot; save a durable, concise reproduction receipt under `merlin/examples/atlas/whole-model/evidence/` only after validating its source hashes, pipeline modes, program counts, and diagnostics. Avoid committing large generated kits.
2. Connect the TorchAO/model2MLIR E8M0 FP8 graph through Merlin: recognize/fuse the FP8 pack/clamp sequence, preserve per-contraction scale decisions, and test a representative real π₀.₅ expert projection before attempting the whole expert graph. Distinguish source quantization from generated host conversion.
3. Move from separate diagnostic regions to a source-equivalent executed layer, then a full application. Measure on pinned `npu_model` with `numerics="rtl"` and the VCS-calibrated memory curve; verify emitted binary, exact operands, DMA bytes, output, and unit occupancy. QEMU/Spike host timing and RTL/FireSim are separate evidence tiers.
4. Expand powers-of-two one-axis M/N/K, attention, and convolution sweeps; explain plateaus from tile counts, launch structure, or fixed DMA/scheduling costs using actual generated programs. Do not infer full-layer utilization from one body.
5. Recheck the published PRs and CI read-only before saying either is ready to merge. Preserve Nicolas's commits and add fixes as commits on top. Do not push or comment.

## Suggested skills

- `diagnose` for the TorchAO pack/clamp integration failure or future optimized-pipeline regression.
- `review` for a fresh PR diff and merge-readiness audit against the current published heads.
- `paper-figure` when producing final decomposition, shape-sweep, and utilization figures from verified receipts.
- `handoff` again when transferring a later session; keep this file updated only with new verified state.
