Use `schedule_program` on placed MLIR to inspect the host/device graph, SSA result ports, and residency requests. Request `group_candidates: true` before selecting a group. This menu covers contiguous dispatches connected by SSA dependencies. For independent products with a common input, use the fusion and residency candidates from `development_choices`. Use `schedule_verify` to check the structure of a dense proposal. For `schedule_commands`, pass the source-bound SCF command module with the `merlin.scf_commands` attribute and request `effects: true` to see verified SSA event edges and storage ranges. Target ISA and LLVM artifacts have their own checks. Use `schedule_rolling` to recheck a realized convolution schedule against its compile receipt. Review target effects and exact outputs before comparing modeled cycles. Promote the reusable rule and policy in the OOT compiler. Keep input-specific choices and timings with their replay evidence.

For an eligible structured branch, the compiler plan can set `placement.conditional` to `true`. Check both predicate values and the `schedule.if` captures, branch results and observed call paths. Monitor the untaken symbols during replay as well. Keep automatic timing search and residency policies on unconditional graphs. This mode uses the backend's canonical synchronous host ABI.

When a compilation publishes `command-scf-lowering.json`, call `schedule_commands` on that receipt with `receipt: true` and `effects: true`. If it lists several dispatches, pass the lexical `dispatch` index. This follows the relative path in the receipt and checks the artifact's digest before reading its events.

When the run provides `schedule_completion`, call it on the same command IR
or receipt. The evaluator supplies the design, CIRCT facts and command
contract. The result checks the scope of each launch and wait.

Set `placement.loops` to `true` to consider a raw matrix contraction in a host-driven `scf.for` with scalar carries, invariant matrix inputs, and scalar reads of the result. Review the `schedule.for` bounds, captures and ordered yields. Test zero, one and several iterations and inspect each executed command occurrence.

`placement.tensor_loops` enables a single owned dense carry with private input and output staging. Check that the seed stays unchanged, the untaken path preserves the carry, and each taken path completes its device store before the host updates the carry.
