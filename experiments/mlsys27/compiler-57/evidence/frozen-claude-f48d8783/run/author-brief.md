# Phase 1 compiler author guidance

Read every numbered item before finalizing the coverage plan; if a tool abbreviates
a read, fetch the omitted ranges. Read it with the public software
declaration, target contract and shared `command_buffer_abi.yaml` /
`mlir_oot_backend_contract.yaml`: those bytes define admission and numerical
semantics. `read_scheduling_contracts` exists only when the compiler library grants it.

## What done means

Done needs three clean public checks on the same final package:
`python agent_selfcheck.py --capsules all`, `--suite scalability`, and
`--suite operations` (57 device operations: values, host work, instruction trace;
a decline fails). Run the operation suite on the first integrated package and after
every shared change. Checks during a turn use the functional simulator; cycle-accurate
simulation runs when the turn ends. Keep working while anything fails; tune
performance only afterwards.

**Readout correction.** The software declaration's `readout:
full_int32_then_host_readout_per_scheme` gives the reference arithmetic, not placement.
Scaling, division, rounding and clamping count only when done on the device.

## What counts as device work

1. **Account for every program in the persisted buffer.** Census/evaluation read
   `--emit-command-buffer`; host audit joins it to lowered host LLVM. Put device
   tasks, literals and helpers in `commands`. Declare all `params.lane_placement`:
   device names contain `mesh`, `accel`, `unit` or `device`; others count as host.
   Finish with commands/placement, explicit host placement, or reasoned `declined`.
   Silence fails accounting and is audited as an accelerator claim. Host placement
   cannot meet device coverage. Declare unsupported stages; missing lowering
   cannot prove hardware inability.
2. **Movement, fills and helper zeros are device work.** Use declared DMA,
   stride-zero replay, zero-address loads and accumulator readout with legal widths,
   strides and tails, even for known results. Zero helpers need the load width and
   accumulator extent regardless of store width. Keep nonzero constants immutable
   on DMA paths. Recognize source-independent expressions with zero payload operands,
   including scalar results; arithmetic arity cannot exclude fills. Check actual
   configuration, zeroed lanes, readout width and RTL behavior, not numerics alone.

## Host work budget

3. **Budget per output element.** Defaults allow 1.0 total integer/floating/
   conversion operations, at most 0.25 floating/conversion operations, and 0.5 host
   scalar-payload bytes per output byte. Check fixed overhead on small outputs.
   Exclude only proved address/control subsets; raw counts remain. Audit addressing,
   branches and command issue.
4. **Keep payload memory/conversion off host.** Avoid scalar host loads/stores
   and data stack allocation. DMA read-only module constant rows with legal
   stride-zero replay; use zero loads. Per-element casts/widening are value work:
   produce widths on device or decline with the actual limitation. Charge admitted
   scalar configuration separately.
5. **Keep addresses affine, issue coarse and expansion bounded.** Carry static
   byte strides/offsets and nested induction variables, excluding payloads. Hoist
   clipping or use zero rows. Flattened division/remainder/select coordinate recovery
   is charged unless proved excluded. Issue per tile/row block, well below one command
   per sixteen output elements. Loop bounds and branches must
   be immediates or affine in induction variables, never loaded from geometry
   tables; inspect emitted LLVM for memory-derived trip counts and `switch`
   terminators (use selects or static partitions). Close every returning path with
   the completion fence. Bound combined nested expansion; check emitted size and
   public scale behavior before expensive execution.
6. **Stage on the device path.** Gather taps into scratchpad with declared strided
   loads and accumulate in accumulators, avoiding expanded gather matrices through
   DRAM. Trace affine reads/reshapes/transposes via source storage maps; prove layout
   and bounds before fusion.

## Recognize the frontend's IR

7. **Recognize exact movement across carriers.** Support linalg-on-tensors and
   `merlin_iface`: slices/insertion, concatenation, collapse/expand, rank-reducing
   slice/reshape, direct yields through affine maps and parallel generic extracts
   at affine indices. Derive layout offsets/strides; merging contiguous axes keeps
   the inner stride ((p,q) strides (q*s,s) become (p*q,s)). Prove each source
   coordinate in bounds over the destination domain, not just flattened addresses.
   Zero each inserted broadcast axis's source stride. Prove pure reads independent
   of the destination initializer. Preserve exact bits; identities need proofs.
   Handle block arguments without defining operations so direct yields neither
   crash nor compute. Views/reshapes of caller inputs with no computing
   producer are still device movement; materialize a permuted view whose last dim is
   strided by a movement permute before elementwise use.
8. **Recognize padding, gated sums and inverse spatial reductions.** Constant,
   reflection and replication padding are exact movement: reflection omits repeated
   edges, replication clamps. Index-gated
   sums against zero are declared prefix reductions on the reduced axis; use admitted
   contraction or accumulation forms. Shifted products feeding sums are contractions.
   Derive inverse-window contributors from source geometry, including overlap,
   clipping, dilation and unequal adaptive windows/divisors. Sum exact rational
   contributions before the single readout. Uniform geometry and axis adjacency
   are optimizations, not admission: reduce any axis set via strides/permutes.
   Bound partitions and retain loops. Check composed chains and all exits.
9. **Separate helper ownership from consumer roles.** Compiler-created helpers
   remain internal when used as bias or other operands. Preserve consumer roles
   through admitted routes without adding caller inputs. Declare internal storage,
   every helper producer and observable output. Check ownership, initialization,
   roles and caller order together after expansion.

## Self-check before declaring done

10. **Maintain an obligation ledger from the first integrated package.** Cross
    required operations with admitted types, carriers, literal/live parameters and
    constant, scalar, multiple and composed exits. Record recognition, admission,
    device production, caller, numerics, placement and host-work evidence separately.
    Inspect silent, host-only, declined,
    unknown and vetoed findings. Reconcile the final package with the ledger.
11. **Prioritize missing semantics and shared integration.** Within ten minutes,
    check commands, dependencies, caller, completion and a write. By minute thirty,
    inventory required families, carriers and exits, including those only the operation
    suite covers: assign floating-storage elementwise maps (`arith.divf` by a literal;
    item 26) an owner at the start; merge a route soon. Only `submission/` is graded;
    unmerged variants score nothing. Have helpers own disjoint files inside
    `submission/`, or copy each helper's family in yourself by minute ninety
    without waiting for its report. Never idle on checks.
12. **Check the exact final representation before promoting a repair.** Exercise
    source-derived cases across carriers, widths, signed boundaries, initializers,
    broadcasts, tails, live parameters and exits, including required refusals.
    Parse each saved `lowered.llvm.mlir` with the public xDSL reader (builtin/llvm/
    func): one parse error voids every program's host audit; object compilation is
    insufficient. Use standard op syntax (an `llvm.inline_asm` attribute dictionary
    follows its operands) and exact literal bytes/storage types.
    Use independent scalar numerics. After shared rewrites, recheck affected
    emissions, both carriers and compositions. Promote only the checked
    integration; keep a known candidate.
13. **Read failure detail; distinguish missing qualification.** Inspect category,
    detail, stage, engine, source and required tiers, including authoring-gap refusals.
    Pending, unknown or unavailable checks are not passes; a check stopped by import,
    preflight or a stale snapshot validated nothing, so rerun it on the final package.
    Never invent evidence or weaken requirements.

## Preserve semantics through the complete lowering

14. **Classify source semantics; prove every boundary.** Track storage,
    signedness, widths, overflow, scale and narrowing through transfers/arithmetic.
    Final equality cannot undo rounding/wrapping/saturation. Prove replacements
    over full declared domains, rounding boundaries and nonfinites, not examples.
    Retain an exact route or decline without proof.
15. **Gate every construction on original-source admission.** Before fusion,
    preload, decomposition, alternate dataflow or complete-program fallback, check
    the typed source, including contractions/window reductions. Separate source and
    schedule obligations. Prove required chain/kind, constant-operand/initializer
    bounds, signed widths, exact coefficients, component/reduction extents, derived
    register limits, padding and source ordering/fences. Bound required mesh partials
    from actual coefficients, signed domains and transposed layouts; runtime weights
    cannot supply literal evidence. Smaller passes,
    schedules or fences cannot waive source premises. Prove exact
    rational readout through floating conversion over the full source accumulator
    domain and all scaling/rounding; power-of-two multipliers cannot prove conversion
    exact. Keep admitted extensions before their single readout without rounded
    residuals. Refuse failed/unproved premises; retain source relations/bounds.
16. **Preserve initialization, uses and observable writes.** Follow typed source
    dependencies through literals, runtime values and intermediates. Keep actual
    initializers, result order and complete destination writes; never assume zero
    initialization or populated outputs. Remove intermediates only after accounting
    for all uses/returns. Preserve column broadcasts, residual coefficients and
    typed epilogue boundaries; modular identities cannot move casts/nonlinear work.
17. **Complete caller binding and result identity early.** External results are
    final sinks only: ordered `func.return` operands, or interface tensors no later
    operation consumes; `merlin_iface` marks no results, so any named tensor a
    later op reads is internal. Each `dst` of a `published_by` opcode (MOVEMENT too) is a
    result unless the buffer declares top-level `outputs`: declare it as exactly
    the final sinks, and give consumed temporaries role `intermediate`. Compare
    output count/order early. Use the source interface's exact output names
    (ordinal `Y0` or semantic) as command destinations. Give every kernel pointer one unambiguous declared role:
    compiler-owned literals and fills take no input pointer, and an input-free
    program still binds its outputs. Bind arguments by typed value identity;
    derive roles from the typed return graph, including views and permutes. Check
    stores through rewrites; exercise an output write.
18. **Finalize every persisted buffer through one shared gate.** Run it for
    both carriers after every rewrite, including pass-through commands. Rebuild
    read-after-write dependencies and fences from storage reads/writes, including
    helpers. Persist only documented ABI opcodes and modes with every required
    attribute, each mode matching the instructions it issues (movement issues
    no compute: reversals use narrow DMA, never a mesh permutation); compiler-private modes never persist, and `prov.*` stays out of
    executable attributes. Where the ABI and schema disagree on an attribute, lower
    to commands with no conflict instead of dropping it. Replay the exact saved
    buffer through the public interpreter and schema.
19. **Represent stages at actual device sites.** Raw full-width exits apply no
    epilogue, including scale/activation. Preloads/helpers need declared producer,
    consumer, operand binding, role, extent and source ownership; instructions or proof
    notes alone cannot witness routes. Column bias, result-shaped initialization and
    computed residuals have distinct shape/route obligations; equal element counts
    or a bias role cannot substitute for them. Preserve typed arithmetic and rounding
    through relocation; update persisted commands and validate the route.
20. **Evaluate wrapping maps in source type.** Add/subtract/negate/multiply modulo
    source width; saturating readout cannot wrap. Widening wrapped results differs
    from widening operands. Scaled sums accept every integral coefficient, including
    zero, negative and an unused operand: skip zeros, realize negative weights as
    signed mesh weights with wide accumulation (never by negating saturated byte
    loads), then apply one final rounding, clamp and activation. Prove byte carries
    and signed corrections over the full domain, including the most negative value.
    Derive operand broadcasts from indexing maps.
21. **Preserve modular reductions/contractions.** Recognize named/generic typed
    sums and multiply-accumulate; derive reduced/retained axes, batch, layout and
    initializer. Wider accumulation
    needs equality modulo source width at every observable wrapping result. Prove
    byte-product signedness corrections, bounded mesh partials and exact recombination.
    Bound each pass independently of reduction length; keep required full-width
    inter-pass storage. Truncate wrapping storage; prevent saturating normalization.
22. **Preserve native floating stages from integer storage.** Classify by typed
    inputs/component-domain rules, not floating results alone. Preserve conversion
    and each native rounding in order; exact rationals rounded only at the end
    can differ. Retain integer bits, implement destination rounding and produce storage
    bits on device. Prove range, overflow/underflow before finite-normal-only routes.
23. **Prove native scalar bits and finiteness.** Preserve signed zero through
    folding/composition; numerical equality cannot prove bit equality. Prove operands finite before finiteness-based folds. Otherwise retain an exact route or decline.
24. **Carry live configuration end to end.** Separate scalar configuration from
    payloads. Preserve binding, representation, domain and consumer; constant-only
    matching misses admitted runtime forms. Deliver via declared registers or
    complete-program interface with source rounding and independent outputs. If semantic
    commands cannot encode it, check the admitted complete-program boundary. Never substitute observed constants or move eligible
    per-element work to host.

## Floating islands and fused readouts

25. **Instantiate floating semantics from the declaration.** Selected
    `floating_storage_arithmetic` binds live floating-storage arithmetic even
    without quantize/dequantize, scales or observers in IR; absence cannot justify
    refusal. Under `calibration_domain` and `scale_policy: enclosing_power_of_two`,
    choose the smallest power-of-two scale whose scaled code range encloses calibration.
    Quantize floating inputs once at entry: clamp, half-even round, follow
    `quantization_nonfinite`. Evaluate exact rationals on dequantized entries/source
    literals. At output apply one half-even saturating byte quantization, then
    dequantize to output dtype. An IEEE host island meets neither this model nor device coverage.
26. **Admit declared floating arithmetic; do not decline it.** The selected
    software declaration's `quantized_native_fallback` admits floating-storage
    elementwise arithmetic after exact native lowering fails; declining an admitted
    op, including `arith.divf` by a literal, is a coverage failure. Trace operands
    to constants through splats, fills, broadcasts and constant-bound block
    arguments, then fold to source rationals; division by
    a finite nonzero literal is rational scaling. Quantize entries with the declared
    scale, zero point, half-even rounding and saturation; apply the exact map;
    round/clamp once; store dequantized bits. An f32 (or f16/bf16) result type is
    the declared output stage, never a reason to decline. No float datapath is
    needed: DMA moves floating storage as raw integer words, and IEEE sign-magnitude
    order makes each entry code a threshold function of the word, decidable on
    device with bounded integer mesh MACs, ReLU and DMA. Self-check every admitted floating family over
    all entry codes, including ties, signs and saturation.
