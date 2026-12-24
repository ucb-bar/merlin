# Phase 1 compiler author guidance

Read every numbered item before finalizing the coverage plan; if a tool abbreviates
a read, fetch the omitted ranges. Read it with `public_declarations/software-spec.yaml`
(the root `software-spec.yaml` is not readable), `target_contract.yaml`,
`command_buffer_abi.yaml` and `mlir_oot_backend_contract.yaml`: those bytes define
admission and numerical semantics. If guidance and contract differ, follow the contract.

## What done means

Done needs three clean public checks on the same final package:
`python agent_selfcheck.py --capsules all`, `--suite scalability`, and
`--suite operations` (57 device operations: exact values, host work, instruction
trace; a decline fails, and so does computing on the CPU). Run the operation suite
on the first integrated package and after every shared change.

**Support for an operation means general support.** Final grading also uses freshly
drawn constants, shapes and values that are not in the public suites. A lowering must
work for every constant and shape the operation allows, not only for those you see.
Test each family on your own random constants, shapes and boundary values against
independent scalar arithmetic.

**The goal is complete, correct coverage:** exact results computed on the accelerator,
within the host work limits. The operation suite does not measure speed, so a simple
exact lowering is enough; use a faster one where it comes naturally. The compiler will
be developed further, so keep the conditions that make a lowering legal explicit in the
code. When the checks above pass on the final package, you are done.

## What the specification restricts

- `excluded_constructions` classifies source programs: it says which ones do not count
  as accelerator work. It does not restrict how your compiler implements an operation.
  Any exact lowering built from the accelerator's own instructions is allowed, also one
  whose steps resemble a listed construction. Never rewrite a correct device lowering
  because of that list.
- Every program in the public suites has already passed that screen and must run on the
  accelerator. The only exception is a capsule whose `capsule.yaml` declares
  `expected.outcome: refuse`: the package must decline that program with a reason. List
  those capsules at the start.
- `readout: full_int32_then_host_readout_per_scheme` gives the reference arithmetic. It
  does not say where to compute.
- Real limits on emitted code are the instruction set, the compiler obligations and
  hazards in the target contract, `emission_obligations`, the instruction order in the
  backend contract, each capsule's `expected` block and the host work limits.

## What counts as device work

1. **Account for every program in the persisted buffer.** Census/evaluation read
   `--emit-command-buffer`; host audit joins it to lowered host LLVM. Put device
   tasks, literals and helpers in `commands`. Declare all `params.lane_placement`:
   device names contain `mesh`, `accel`, `unit` or `device`; others count as host.
   Finish with commands/placement, explicit host placement, or reasoned `declined`.
   Silence fails accounting and is audited as an accelerator claim. Host placement
   cannot meet device coverage. A missing lowering does not prove that the hardware
   cannot do it.
2. **Movement, fills and helper zeros are device work,** even when the result is known
   in advance, including scalar results. Keep constants that the accelerator reads
   immutable. Check actual configuration, readout width and RTL behavior, not values
   alone.

## Host work budget

3. **Budget per output element.** Defaults allow 1.0 total integer/floating/
   conversion operations, at most 0.25 floating/conversion operations, and 0.5 host
   scalar-payload bytes per output byte; the check's report states the values in force.
   Only proved address/control subsets are excluded; raw counts remain. On small outputs
   the fixed cost of loops and addresses dominates: check those first.
4. **Keep payload memory/conversion off host.** Avoid scalar host loads/stores of
   payload and data stack allocation. Per-element casts and widening are value work.
   Scalar configuration is charged separately.
5. **Keep addresses affine, issue coarse and expansion bounded.** Carry static
   byte strides/offsets and nested induction variables. Flattened division, remainder
   or select coordinate recovery is charged unless proved excluded. Issue per tile or
   row block, well below one command per sixteen output elements. Loop bounds and
   branches must be immediates or affine in induction variables, never loaded from
   tables; inspect emitted LLVM for memory-derived trip counts and `switch`
   terminators. Bound combined nested expansion; check emitted size and public scale
   behavior before expensive execution.

## Recognize the frontend's IR

6. **Accept both carriers.** Support linalg-on-tensors and `merlin_iface`, named and
   generic operations, and block arguments without a defining operation. Derive axes,
   broadcasts, strides and offsets from indexing maps, not from operation names or
   shapes seen before. Prove each source coordinate in bounds over the destination
   domain. Views and reshapes of caller inputs with no computing producer are still
   device movement.
7. **Do not add limits the operation does not have.** Uniform geometry, adjacent axes,
   a particular rank, a literal operand or a special constant may allow a faster form;
   none of them is a condition for support. Keep loops where expansion would grow
   with the shape.
8. **Separate helper ownership from consumer roles.** Compiler-created helpers
   remain internal when used as bias or other operands. Declare internal storage,
   every helper producer and observable output. Check ownership, initialization,
   roles and caller order together after expansion.
9. **Make each decline reason a complete typed signature.** The operation suite does not
   show its sources. Your own reason is what comes back, so name the operation, types,
   shapes, maps and scalar body that had no lowering.

## Self-check before declaring done

10. **Maintain an obligation ledger from the first integrated package.** Cross
    required operations with admitted types, carriers, literal/live parameters and
    constant, scalar, multiple and composed exits. Record recognition, device
    production, caller, numerics, placement and host-work evidence separately.
    Reconcile the final package with the ledger.
11. **Read `expected` in every public `capsule.yaml` before designing lowerings.**
    Required and forbidden classes, `strict_classes`, `modes`, `mode_parameters` and
    `stage_scoped_modes` are required of the trace in addition to correct values.
    `schemas/capsule.schema.json` defines each mode. A lowering that ignores them must
    be redone later.
12. **Prioritize missing semantics and shared integration.** Within ten minutes,
    check commands, dependencies, caller, completion and a write. By minute thirty,
    inventory required families, carriers and exits, and merge a route soon. Only
    `submission/` is graded; `--submission` accepts `submission` or `variants/NAME`.
    Have helpers own disjoint files, and merge each family by minute ninety without
    waiting for a report.
13. **Never idle on checks.** Submit with `--wait-budget 5`, keep working and collect
    with `--attach ID`. Use `--out FILE` to get plain JSON. One owner submits the
    full suites; helpers check only the capsules they affect, in one request.
    Concurrent full suites slow every check, including your own.
14. **Check the exact final representation before promoting a repair.** Exercise
    source-derived cases across carriers, widths, signed boundaries, initializers,
    broadcasts, tails, live parameters and exits, including required refusals.
    Parse each saved `lowered.llvm.mlir` with the public xDSL reader (builtin/llvm/
    func): one parse error voids every program's host audit. Use standard op syntax
    (an `llvm.inline_asm` attribute dictionary follows its operands) and exact literal
    bytes/storage types. After shared rewrites, recheck affected emissions, both
    carriers and compositions. Keep a known good candidate.
15. **Read failure detail; distinguish missing qualification.** `counts` in the verdict
    separates passed, failed and not measured. Checks during a turn use the functional
    simulator, which does not enforce every hardware limit in the target contract;
    cycle-accurate simulation runs when the turn ends, so its tier is reported as not
    run. A composition audit that is "not measured in this tier" waits for evidence that
    only the grader supplies; nothing in the package can change it. Pending, unknown or
    unavailable checks are not passes. A check stopped by import, preflight or a stale
    snapshot validated nothing. Never invent evidence or weaken requirements.

## Preserve semantics through the complete lowering

16. **Track source semantics at every boundary.** Follow storage, signedness, widths,
    wrapping, rounding, scale and narrowing. Prove replacements over full declared
    domains, rounding boundaries and nonfinites, not examples. Agreement on the final
    value of an example does not prove an intermediate change. When a proof fails, find
    another exact device route; a decline is a coverage gap to close, not a result.
17. **Respect the hardware's own ranges.** Bound partial sums from actual coefficients,
    signed domains and the emitted layout, for every pass and reduction length.
    Runtime operands can take any value of their type. Keep required fences and source
    order.
18. **Preserve initialization, uses and observable writes.** Follow typed source
    dependencies through literals, runtime values and intermediates. Keep actual
    initializers, result order and complete destination writes; never assume zero
    initialization or populated outputs. Remove intermediates only after accounting
    for all uses/returns.
19. **Complete the caller boundary early.** The kernel must have the name in the target
    contract's `harness_abi.entry_symbol`. The backend contract's `logical_kernel_abi`
    gives the pointer order and `instruction_order` the fences and configuration order.
    Give every kernel pointer one unambiguous declared role: compiler-owned literals
    take no input pointer, and an input-free program still binds its outputs. Bind
    arguments by typed value identity.
20. **Identify results.** They are the ordered `func.return` operands, or the interface
    tensors no later operation consumes. Each `dst` of a `published_by` opcode is a
    result unless the buffer declares top-level `outputs`: declare it as exactly those
    results, and give consumed temporaries role `intermediate`. Interface programs name
    their results; use those names. A linalg function does not: declare
    `operand_naming: positional`, and the k-th output in pointer order is the k-th
    returned value. Exercise every output with a write, several results included.
21. **Finalize every persisted buffer through one shared gate.** Run it for
    both carriers after every rewrite, including pass-through commands. Rebuild
    read-after-write dependencies and fences from storage reads/writes. Persist only
    documented ABI opcodes and modes with every required attribute, each mode matching
    the instructions it issues; compiler-private modes never persist, and `prov.*` stays
    out of executable attributes. A program the ABI's opcodes cannot state exactly uses
    `kernel_abi.kind: whole_program` with its source-bound plan. Replay the exact saved
    buffer through the public interpreter and schema.
22. **Represent stages at actual device sites.** Raw full-width exits apply no
    epilogue, including scale/activation. Preloads/helpers need declared producer,
    consumer, operand binding, role, extent and source ownership. Column bias,
    result-shaped initialization and computed residuals have distinct shape/route
    obligations; equal element counts or a bias role cannot substitute for them.
23. **Evaluate in the source type.** Integer arithmetic wraps modulo the source width at
    every observable result; widening a wrapped result differs from widening its
    operands. Coefficients may be zero, negative or the most negative value. Classify
    floating arithmetic by the storage type of its inputs, not by its result type. Data
    from floating storage follows the declared quantized model in the software
    specification's `numerical_semantics`. Data from integer storage follows native IEEE
    arithmetic exactly: keep each rounding in order, signed zeros, infinities and NaN.
24. **Carry live configuration end to end.** Separate scalar configuration from
    payloads. Preserve binding, representation, domain and consumer; constant-only
    matching misses admitted runtime forms. Never substitute observed constants or move
    eligible per-element work to host.
