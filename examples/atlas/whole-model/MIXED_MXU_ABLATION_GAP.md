# Mixed MXU0/MXU1 to VPU ablation gap

`run_unit_ablations.py --include-secondary` emits a 32×32 request with two
independent FP8 products (one MXU0, one MXU1) consumed by one BF16 VPU add.
Each individual unit and an MXU0+MXU0→VPU add graph compile on the current
binding. The mixed graph receives `unsupported_semantics`. This is a compiler
coverage result, not an Atlas hardware failure or performance measurement.

The general DAG path in `atlas-mlir/python/atlas_mlir_native/binding.py`
currently fixes every matrix node's result type to `MXU0_POLICY` in
`_mxu_bf16_dag_request`. Its source-domain check expects only
`MXU0_INPUT_DOMAIN`. The selected program validator, emitter, and timing checks
also identify matrix instructions by `atlas.mxu0_reset_tile`; the execution
plan names the operation `mxu0_bf16_dag`. The separate simple-tile path admits
`MXU1_POLICY` and `atlas.mxu1_reset_tile`, but it does not connect that result
to a mixed DAG. Changing only the request predicate would therefore permit a
graph whose selected instruction and numerical policy are not checked as MXU1.

A correct mixed path needs all of the following together:

1. Per-matmul unit and input-domain validation in the DAG request and rule
   selection, preserving distinct MXU0 and MXU1 arithmetic contracts.
2. Physical-register and selected-order checks for both matrix reset rules,
   plus checked timing gaps and instruction effects for their different
   pipelines.
3. Emission and an execution-plan identity that record both units, followed by
   an independent scalar Atlas-arithmetic oracle for each product and the BF16
   VPU add.
4. Numerical execution on the pinned cycle model, verifying output bytes and
   cycle-level simultaneous activity before calling the schedule overlapped.

Until then, two separate matrix programs followed by a standalone BF16 VPU add
can serve as a **serial three-launch baseline**. The standalone add's input
premises must be established for the selected operands. That baseline cannot
measure mixed-unit overlap and must include all three launches and transfers
in latency.
