# Atlas: whole-model entrypoints

Whole-model inspection and accelerator deployment are different operations.
Start with an existing [model2MLIR capture](../../../docs/guides/model2mlir.md)
and its real weights/manifest, then follow the shared
[lowering and tensor-inspection guide](../../../docs/guides/model_lowering.md).
`merlin lower` consumes that capture and writes invocation-owned IR stages and
audit records beneath a fresh configured output destination. It invokes native
lowering tools; it does not by itself run or certify an accelerator compiler.

The [accelerator workflow](../../../docs/guides/whole_model_on_accelerator.md)
has separate provider, toolchain, model and execution prerequisites. Select the
exact [target descriptor](../target/descriptor.yaml) and independently qualified
compiler/support inputs; do not substitute another target's historical result.
A Phase 1 capsule certificate is not whole-model numerical or timing evidence.

Keep captures, weights, binary tensor payloads, lowered programs and execution
receipts outside examples. Preserve capture hashes and link each new result to
the exact compiler and target evidence. Compact IR views are inspection artifacts,
not executable replacements. No independently qualified Atlas whole-model
deployment is supplied here.

To inspect the actual generated Atlas package on a held-out capture, install
the experiments package and use its deterministic evaluator:

```sh
python -m merlin_experiments.model_qualification \
  --bundle /absolute/held-out-capture \
  --package /absolute/generated-atlas-compiler \
  --target atlas \
  --evidence-bundle /absolute/saved-phase0-evidence \
  --lower-native \
  --out /configured/out/artifacts/model-qualification/atlas-inspection-001
```

The fresh, read-only output binds exact compiler, capture, weights, session and
target-evidence bytes. Check actual emitted IR and command-buffer contents, not
just a zero exit code: a pass-through graph, empty buffer or explicit decline
does not establish target lowering. `status: completed` only means the diagnostic
observation completed. It never grants a compiler or whole-model certificate.

`--lower-native` audits every complete declared program through the shared LLVM IR
route and binds its weight sidecars. `full_native_lowering_verified` is independent
of Atlas offload or numerical execution: read the OOT compiler decisions separately.
The generated `README.md` links each program's lowering index. Preserve all stages
of TinyLlama prefill/decode and SmolVLA prefix/denoising/action decode; a single
diagnostic stage cannot stand in for the whole workflow.

See the [evaluation walkthrough](../../gemmini/whole-model/README.md#evaluate-a-generated-compiler-without-tuning-on-validation-models)
for receipt fields, resource limits, optional single-forward `--execute`, host
fallbacks and the current multi-program execution limitation. Full TinyLlama,
SmolVLA and ResNet-50 are held-out validation workloads, never capsule derivation
or tuning inputs. Partial checkpoints, synthetic data and one denoising stage
remain explicitly diagnostic. The evaluator uses the selected OOT compiler and
saved facts; it does not download a model or silently select a reference backend.

## Pinned SmolVLA quantized action measurement

[`smolvla_quantized_full_seed0_workload.json`](smolvla_quantized_full_seed0_workload.json)
is derived from the full pretrained model2MLIR three-stage session captured
with the Atlas TorchAO E8M0/FP8 policy. It declares one prefix, ten flow
steps, and one action decode, all timed. The synthetic input and
`source_paper_ready: false` status are preserved. The `complete` phase names
are required coverage slots, not claims that a complete stage fits or has run
on Atlas. One attention head, expert MLP, or gate projection may be compared
as a diagnostic but cannot fill those slots. Diagnostic manifests use
`workload_scope: "diagnostic"` and never emit `full_chunk_*` totals, even
when every diagnostic phase passes.

The policy ID is
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.
Its source plan, numerical receipt, and M50×N128×K720 gate fixture are in the
sibling model2MLIR task's `workloads/smolvla/fixtures/full_session_seed0`.
The three-stage source capture is 705 MiB of packed weights per neural stage,
and its source prefix KV cache is 4,628,480 bytes. The physical no-DRAM board
must therefore use compiler-generated streamed phases with explicit state
and transfer accounting. The [measurement contract](MEASUREMENT_CONTRACT.md)
keeps those board receipts separate from DDR3 FireSim timing and refuses
whole-chunk totals until every declared phase has qualified receipts.

## Native application work census

`profile_application_work.py` binds dense source contractions to the
compiler-selected output buffers and verifies their machine program hashes
and MXU unit fields. It handles batch broadcasting and RHS orientation,
excludes dead source nodes, and leaves mixed-unit or hidden fused work
unassigned rather than inventing a split. Source op ordinals must not be
used as region IDs: constant folding and fusion change that correspondence.

```sh
python examples/atlas/whole-model/profile_application_work.py \
  --application "$APPLICATION_DIR" --stage flow_denoise --invocation 0 \
  --out "$TMPDIR/flow0-static-work.json"
```

This is static accounting, not an execution receipt. `execution_qualified`
is false and runtime cycles/utilization stay null. The per-operation shape
census is not a universal VPU lane count: dtype conversion, reductions,
masking and compiler decomposition need the operation-class rules in
[`UTILIZATION_METHOD.md`](UTILIZATION_METHOD.md). Only measured execution
can fill the stage/invocation coverage slots above.
