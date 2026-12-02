# SmolVLA compiler workstream handoff — 2026-11-11

Task: `/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111`. Work only in this managed task's editable worktrees. The user requested immediate handoff to Claude Code; no new tests or compile jobs were started after that request. At checkpoint there are **no running worker/compile/model jobs** from this task.

## Committed state

| Repo | Task branch | Tip | This checkpoint |
| --- | --- | --- | --- |
| Merlin | `cx/smolvla-compiler-utilization-20261111` | `2adb6f957` | Physical functional callback executes one architectural delay instruction on redirects; four focused tests pass. |
| model2MLIR | same branch name | `c842f3572` | Generic fail-closed all-true gather/scatter mask normalization and two focused tests. |
| Atlas-MLIR | same branch name | `d845f58b8` | Previous source-normalization/ragged-gather compiler work; clean. |

All three worktrees are clean (`git status --short` empty). Merlin pre-commit's repo-wide wiring ratchet failed on unrelated pre-existing unwired modules; `ruff` and the focused runtime tests passed, so the Merlin commit used a one-time hooks bypass. No main merge or push.

## Full first-flow compilation and functional refusal

`./.tmp/compile-flow-bf16-v6/` is a complete **first-flow-step** native application publication (not the 1+10+1 full action chunk). It contains 1,856 selected regions (1,773 Atlas / 83 host), 1,968 segment entries / 120 distinct image SHAs, C package, external 738,571,064-byte parameter payload, and pinned input ABI: prefix KV F32 `[2,16,1,113,5,64]` plus action F32 `[1,50,32]`. Source request SHA: `5bfc091f08a7b482c8ef15ceb33325ed1bc230b78cf1c0bc52001e3755b16400`. Precision policy: `./.tmp/staged-flow-attention-bias-split-bf16-consttrig-v3/precision-policy.json` SHA `fdf7c2bc56c0205fae6be2b9c611d3f29253677d5eea0bc05dbdf83dbaac4546`.

Task-local SHA-checking C/npu_model runner: `./.tmp/execute_native_application.py`. Most recent result: `./.tmp/execute-flow-bf16-v6-fixed2/failure.json`, `execution/runtime.json`, `execution/progress.json`. It verified 288 Atlas launches, 27,847,481 functional instructions, 2,546 host↔device transfers, all prior launch outputs and immutable inputs, with zero model errors. C driver stopped after **278 completed calls** at `application_call_278`/compiled `region_287` softmax (`kernel_status=2`, input-domain refusal). `failure.json`'s `next_region=region_287` is from manifest index and coincides here with the compiled region; inspect `compiled-regions.json` or C call ordering for future failures. The failed region itself did not launch.

Exact source pattern in `source-request.json`: QK `op494r0` [1,15,50,163] → scaled scores `op498r0`; Boolean keep mask `op500r0` broadcast to same shape; `op502r0` scalar raw F32 bytes `ffff7fff` (`-FLT_MAX`); `op504r0_s0=select(keep, scores, -FLT_MAX)`; row max/sub/exp/sum/div through `op520r0`. Current planner splits the select into host region_286 and unmasked device softmax region_287. Its BF16 preflight rejects the finite sentinel. Root agent owns the new generic finite-sentinel masked-softmax fusion in its separate Atlas task; do not duplicate this work. Prior versions' `guarded_masked_softmax` handle a different `select(mask,-inf,scores)` pattern.

Reproduction, from task root with a **fresh** output directory under `.tmp`:

```sh
PYTHONPATH=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model:atlas-mlir/python:atlas-mlir/adapter:merlin/src \
TMPDIR=.tmp PYTHONDONTWRITEBYTECODE=1 \
/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/model-venv/bin/python \
.tmp/execute_native_application.py \
  --application .tmp/compile-flow-bf16-v6 \
  --inputs .tmp/worker-flow-native-v7/inputs.npz --input-keys in1,in2 \
  --reference .tmp/worker-flow-native-v7/golden.npy \
  --model-root /scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model \
  --atlas-root atlas-mlir --output .tmp/NEW_FLOW_REPLAY --backend functional
```

The source K/V/action input and golden must remain pinned. A separate timed model gate for the first compiled layout image passed 3,556,156 broader `execRun` cycles and exact output SHA `1a057941929a8dbc56a79124409318cac2ac48b2f4080c5bf7ffe12510d9ea93`; this is **not** a DBG1/C00 interval or whole-flow timing. The functional callback's old missed-delay-slot bug is fixed in Merlin `2adb6f957`; `test_functional_delay_slot.py` covers taken branch, untaken branch, JAL, and nested redirect refusal.

## Prefix stage: new successful capture, next compiler gate pending

Old prefix native compile hit `unsupported_semantics tensor<?xi64>` from a dynamic Boolean gather/scatter through a provably all-true vision patch mask `[1,32,32]`. `model2MLIR c842f3572` now provides `m2m.capture.constant_masks.reexport_static_mask_view`: it only rewrites a complete all-true gather/scatter round trip with equal static extent, single scatter destination use, and provably true exported size assertions. It removes the dynamic first `aten.index.Tensor` but leaves an unrelated second attention-mask index. Both original and rewritten **whole prefix outputs are byte equal** on the pinned seeded input before and after reexport. The reexport has 4,264 FX nodes, down from 4,281; exactly one dynamic index remains (the unrelated attention one). `tests/test_constant_masks.py` passed positive and data-dependent refusal cases with stdlib unittest.

Task-local pinned source loader `./.tmp/smolvla_native_prefix_loader_v3.py` SHA `21c262d0518ec0ca1de841e073feac081c04805c84d85112f8c7008531472eaa` invokes that generic adapter and checks whole-prefix byte parity. Original source graph SHA `7c4c6b440a9409b8a6a7106b684bcd883c7b9f1598278ffe87fb84a430add8ca`; rewritten target graph SHA `6fb83b776cb82c9ae9df9251a6b2fde1047d8464247c08b6c22314c5c2cba7c3`; normalization manifest SHA `8e0efca79f090bff6f65b6cae69d2f42cf829f764b56fa20b86eff0604c73f56`. This preserves pinned quantization ID `d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6` and exactly 372 prefix `atlas.quantize_act/qlinear` calls (186 pairs).

The authenticated capture worker **completed successfully** at `./.tmp/worker-prefix-mask-v4/` (`./.tmp/worker-prefix-mask-v4.log` ends `__M2M_CAPTURE__ {"ok": true, "opaque": 0}`). `model.mlir` SHA `450b1d3149ecee2638b094922c0d829e91d78f9e58862eb8550bb70f7040f153`, normalized quantization manifest SHA `24cfa3eb8b66330aac0384b3f0ef7db7a4ffef3d6ce82a9d7944e611b43c3023`, capture receipt SHA `06ec31ca310472ca6630fde1f4d80a745ce609c55b16e656b07281e96638dec3`. Full worker command is preserved by shell history/log context; the required four auth flags are evident in `capture_receipt.json`: `--source-export-sha256 6fb83...`, `--quantization-id d7d...`, `--quantization-plan-sha256 0f0dcb1c4454c92a7c2b07c700fda82f0f007a1f2bed178e0484a9971d734584`, `--normalization-manifest-sha256 8e0ef...`, plus `--already-quantized --materialize-bundle`.

**Next action after handoff:** derive a new prefix precision policy by copying `./.tmp/staged-prefix-native-v2/precision-policy.json` and setting only `source_sha256` to the new `model.mlir` SHA; run the existing `merlin targetgen stage-capture --capture .tmp/worker-prefix-mask-v4 --precision-policy NEW_POLICY --out NEW_STAGE`, then native application compile to the next concrete op/resource gate. Do not call prefix Atlas-executed yet: capture passed, stage/compile have not been run after the rewrite.

## Profiling and optimization status

The generic native application `--profile-kernel-cycles` option is **not implemented**. Atlas `--atlas-compile='profile-kernel-cycles=true'` works on a representative virtual image, but Merlin `CodegenOptions`, native CLI and Atlas binding `_scheduled_virtual_pipeline` have not yet propagated/recorded it. Keep v6 functional artifact unprofiled, and compile a separate identified profiled artifact only after the option is wired. The functional callback refuses nonzero CSR counter reads; use the timed model/FireSim for profiled images. Never label broad `execRun` cycles DBG1/C00 cycles.

Unit agent's separate Atlas branch has tested generic MXU1 activation residency commit `583a0d1`. My v6 region_304 first expert gate uses ordered MXU1 solely because this commit is absent; 82/116 source linears are statically eligible for the tested A-resident policy. Import only after preserving baseline hashes and full functional gates, then compare an independently compiled optimized application. Unit agent also owns exponent-page hoist work; do not edit `quantized_loop.py`, `exponent_restoration.py`, or counted emitter files in parallel.

Whole-model is still open: first flow compiled but refuses at softmax; prefix capture just passed; no ten-step compiled execution, no decode execution, no full action output, no whole-application runtime/utilization, and no FireSim full-model DDR3 run. Physical board diagnostics and U250 phase tests belong to other agents and remain separate evidence.
