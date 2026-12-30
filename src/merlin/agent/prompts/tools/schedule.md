When `oot_compare` is available, test each new pass in the current pipeline.
The `schedule` field compares final commands and changed tensor payloads
in [without, with] order. If a later pass undoes reuse or adds transfers,
compare both pass orders on the same seed. Try shapes on either side of a
resource limit and include a partial tile. Keep a reusable guard only when
outputs pass and timed results support it. A change in issue order can
improve cycles with identical transfer counts.

Use `schedule_program` on placed MLIR to inspect the host/device graph, SSA result ports, and residency requests. Request `group_candidates: true` for contiguous dispatches connected by SSA dependencies. For independent products with a common input, use `development_choices`.

When authoring dense lowering, construct a `schedule.plan` from the original operation, hardware facts and assigned storage. `schedule_verify` checks the proposal and can compare its binding to a placed dispatch. Your compiler must consume the plan through the verified lowering and emit command SCF. Use `schedule_applied` with your authored proposal and `command-scf-lowering.json` to recheck the decision, command materialization and emission artifact digests.

If the OOT compiler declares a `commands` level, read the `commands` path
in `command-schedules.json` relative to the compile directory. For a single
pass, use its recorded before/after IR paths. Use `schedule_products` with
that stage and, when available, its `before` file. It replays the products
against the evaluator's design, including buffer bounds and reduction
coverage. Compare each routine’s `tensor_payloads` with `before.tensor_payloads`.
Fewer transfers at equal bytes indicate coalescing. Fewer input bytes can
indicate reuse. These are logical payloads including repeats. Use the
linked program to measure actual cycles and check numerical outputs.

Use `schedule_commands` to inspect SSA event edges and storage ranges. Request `stream_out` to save bounded synchronous command operands with buffer-relative byte offsets. `schedule_rolling` rechecks an emitted convolution window against its source and compile receipt. Use `development_replay` with an `out` directory to retain the checked compiler artifacts and timing for an assigned case. Promote the reusable rule and policy in the OOT compiler. Keep input-specific choices with their evidence.

Use `schedule_transform` to apply an authored upstream Transform sequence to
an actual MLIR payload. It records source, sequence, tool and output digests.
Inspect the rewritten operations, check outputs and time the resulting
compiler. The generated xDSL OOT driver can run the sequence automatically at
its declared dialect level.

Use `schedule_dma` to inspect bounded native Affine and MemRef transfers.
For bounded SCF code, `overlap: true` tries moving an independent load
ahead of another transfer's wait. It checks initialization and the order
of conflicting DMA and scalar memory effects. The receipt says whether the rewrite applied. The target
still needs a physical emitter for its channels, address spaces and waits.
Keep host control flow in SCF, affine access maps in Affine and pass
composition in Transform.

For an eligible structured branch, the compiler plan can set `placement.conditional` to `true`. Check both predicate values and the `scf.if` captures, branch results and observed call paths. Monitor the untaken symbols during replay as well. Keep automatic timing search and residency policies on unconditional graphs. This mode uses the backend's canonical synchronous host ABI.

When a compilation publishes `command-scf-lowering.json`, call `schedule_commands` on that receipt with `receipt: true` and `effects: true`. If it lists several dispatches, pass the lexical `dispatch` index. This follows the relative path in the receipt and checks the artifact's digest before reading its events.

When the run provides `schedule_completion`, call it on the same command IR
or receipt. The evaluator supplies the design, CIRCT facts and command
contract. The result checks the scope of each launch and wait.
Request `physical_storage: true` to additionally check absolute local rows
when the command operands and effects have a fully modeled static scope.

Set `placement.loops` to `true` to consider a raw matrix contraction in a host-driven `scf.for` with scalar carries, invariant matrix inputs, and scalar reads of the result. Review the original bounds, captures and ordered yields. Test zero, one and several iterations and inspect each executed command occurrence.

`placement.tensor_loops` enables a single owned dense carry with private input and output staging. Check that the seed stays unchanged, the untaken path preserves the carry, and each taken path completes its device store before the host updates the carry.
