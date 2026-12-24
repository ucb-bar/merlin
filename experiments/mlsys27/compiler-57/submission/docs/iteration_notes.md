# Iteration notes (cross-round memory)

## Round 1 (2026-12-23)
Harness facts learned from checks:
- LLVM entry symbol must be `kernel_entry`, plus a no-argument `kernel_complete` containing only `fence`. Trace must open
  with FENCE. Pretty `llvm.inline_asm` / `llvm.mlir.constant` cannot carry an attribute dictionary readable by both MLIR and
  the public xDSL reader: tagged operations use the generic form.
- L3 (Verilator) is deferred to the end of the turn; `pass` in a self-check means L0-L2.
- SY_micro_model is gated until 80% of operation capsules pass.
- `agent_model_check.py check --model resnet50|smolvla|tiny_llama` answered "BundleError: no bundle manifest at the selected
  numerics bundle" (infrastructure): no model result exists.
Design: devir.py (affine device loops) -> llvm_emit.py; program.py = ABI-level program; linalg/ matchers; lower/ lowerings;
wholeprog.py = kernel_abi whole_program boundary; hostgen.py + linalg/mixed.py = host islands for whole models.
Author-side tools (outside submission): devtools/devsim.py (functional + RTL ordering hazards), llsim.py (runs emitted LLVM),
sweep.py (structural corpus sweep).
- Refusal protocol: every entrypoint exits 0; the command buffer carries `declined`. A nonzero exit is graded MUST_REFUSE_VIOLATED.
- Command buffer: a FENCE command is owed between a writer and a later reader of its tensor (cmdbuf._fenced). AFFINE_MAP cannot
  be persisted (ABI says activation is a string, schema says array). i32 readouts may not declare relu. Tensors cannot carry
  literal contents: only FILL states constants. Result-publishing commands must appear in return order. Output names must be
  the source SSA/interface names.
- Whole-program form (wholeprog.py) with `commands: []` passes at L2; L0/L1 are then reported `skipped`.
- Spike: mvout from SCRATCHPAD row >= 1024 crashes the extension (exit 255). Loads into and mesh reads of high rows are fine.
- `composition audit: 'composition_evidence'` appears on every accepted SY_composition_* capsule. The schema says the grader
  supplies that record; nothing in the package can or should. Reported, not worked around.
- `--capsules all` once died broker-side ("budgeted model cannot drop a foreign or incomplete original execution owner").
Inferences, not specified facts (recheck if a sealed variant fails):
- Output-stationary request is not stated in the source. Rule in linalg/compositions.py: literal weights, K > 16, power-of-two
  gain, no seed/extension, not a unit-weight window mean.
- Max pooling behind an int8 readout in linalg is declined with the public reason although the RTL has 2-bit pool fields.
- Operand sums seed the accumulator with a 0 @ 0 mesh pass because their capsules require PRELOAD/COMPUTE classes.
- SY_micro_model cannot be graded here: 4 of 4 requests that opened its gate (three `all`, one 7-capsule subset) ended in the grader
  error above, including one whose snapshot declined the model. Use sharded requests without it; check it locally with
  devtools/test_micro_model.py (quantized-vs-float corr 0.99858, capsule.yaml publishes cosine 0.99867).
- Operation suite reached 57/57 (115/115 cases); a device task without commands must still declare params.lane_placement.
- linalg/scalar.fold must stay memoized: bodies are shared DAGs and tree recursion took 24 s on SY_micro_model.
- Requests are queued; submit with --wait-budget 5 and collect with devtools/verdict.py --attach.
- Final candidate of round 1: 320/320 core (without SY_micro_model), 111/111 scalability, 57/57 operations on Spike. Only the 43
  composition_evidence findings remain. Next: read the L3 results when they appear; first suspects on an RTL-only failure are
  ordering hazards (see contract compiler_obligations) and the output-stationary path; then re-try the model checks.
- Constant buffer offsets are emitted as getelementptr: the resident_reuse audit cannot follow ptrtoint + add.

## Round 2 (2026-12-24)
- Grade of the round 1 candidate: 257 of 321 rows, no functional failure (197 clean at L2, 18 refusals met, 42 composition_evidence).
- `--sim verilator` is accepted but silently runs SPIKE (`"sim": "spike"`, `tier_engines`). Always read `sim`/`tier_engines` before
  calling a pass RTL. There is still no RTL result.
- devsim.py now enforces every contract compiler obligation Spike cannot show, plus DRAM write-after-read and overlapping stores.
- frontend_linalg: integer programs whose component matcher finds no admitted device form (abs, clamp, x*y, max, shifts, extui)
  become declared host programs (mixed.host_route). Refusals by other matchers stay refusals.
- Source-form probes: devtools/probe_components.py, probe_compositions.py, probe_conv.py. A variant reported as "host code" by
  probe_compositions means a readout ran on the host: a coverage failure, not a pass.
- Host islands (hostgen.py, hostmath.py, linalg/mixed.py) now cover slices, inserts, concat, pad, broadcast, casts, literal tables,
  named elementwise ops, returned views, mesh operands that are views, and exp/exp2/expm1/log*/tanh/erf/sin/cos/rsqrt/powf inline
  (no libm; f64 evaluation, f32 results matched numpy exactly on devtools/test_hostmath.py). nobuiltins stops LLVM from inventing
  memset. Tests: devtools/test_hostgen.py, test_hostmath.py (native execution of the emitted LLVM).
- devtools/fuzz_chain.py: random conv/residual/pool/reshape/matmul interface chains with shared intermediates.
- Round 2 final: 320/320 core (without SY_micro_model), 111/111 scalability, 57/57 operations on Spike; 43 composition_evidence
  findings remain. Implemented: arbitrary-scale residual_add/affine_map (scaled_sum.py, proof over all 65536 pairs), linalg
  convolutions/depthwise/pooling (linalg/convolution.py, lower/depthwise.py), all composition source variants on the device,
  movement-chain fusion (copyfuse.py), float kernels at 0.17 commands per element, bounded emission (unroll planner in llvm_emit.py).
- xDSL reads hexadecimal floats in dense lists as integers; linalg/ir.load restates them as raw bytes. Keep that.
- linalg/convolution.py imports compositions._readout_body: a rename once made the whole package unimportable.
- Next: RTL results (see REPORT "RTL risks"), model checks once the numerics bundle exists, sealed variants of the inferred
  output-stationary rule.

## Round 3 (2026-12-24)
- Grade of round 2 candidate: 259 rows, no functional failure (199 clean at L2, 18 refusals, 42 composition_evidence); L3 not run; model
  checks still fail on the missing numerics bundle.
- frontend_iface.py now rejects unclosed modules, redefinitions, unknown element types, never-committed products and any operation whose
  written signature disagrees with its operands. Before this, a truncated module compiled silently. Tests: devtools/test_cli.py,
  devtools/fuzz_text.py (token corruption).
- devtools/fuzz.py gained `pool` (fused max pooling on commit/conv2d) and `widemove` (i16/i32/i64/f16/f32 movement).
- devtools/probe_wide.py: wide-integer and zero-point forms, device vs host.

## Shapes and RTL loads (after the freeze)
- Seven public int cases passed Spike and failed RTL: int32 accumulator loads of more than 16 lanes. The unaligned reload one byte
  early was not the cause; a 64-byte row at any address needs at most two requests. A zero fill of accumulator rows through a
  shrinking lane is illegal too (it is answered as 32-bit words) and is refused by the same check.
- Integer components accept rank 0, unit axes read at constant index 0, one-element extract/from_elements, empty results and
  reductions over no element. max(x, 0) of any integer width runs on the device (`wide_relu`).
- Tests: `python -m unittest discover -s tests` (functional model in tests/devsim.py, no toolchain needed).

## Native f32 arithmetic of integer tensors (2026-12-23)
- linalg/promoted.py runs after every other device matcher (PRIORITY 90): sitofp, then add/sub/mul/div/fma with literals.
- int8 bodies are tabulated and replayed on all 256 codes at compile time. i32 chains are correct by construction; every node checks
  its loads and accumulator range, and tests/exhaust_promoted.py compares a chain with the host's binary32 unit on all 2^32 operands.
- A product by a general literal sums its shifted copies per operand bit; a quotient is a product with a reciprocal of 50 bits rounded
  up (promote._over has the proof). _Digits.low, the least nonzero magnitude, removes digits which no operand can reach.
- Captured add/sub with alpha hold a fused vector body and an unfused tail. If other * alpha is inexact they are different functions:
  the tile holding both computes both and selects by a literal flag plane. For f32 operands linalg/floating_scalar.py reads the same
  bodies in the declared rational model, where both arms are equal.
- Front ends write an integer scalar which binary32 cannot hold as an i64 literal and a conversion beside the body; linalg/ir.load
  folds it with one rounding, so no matcher sees a run-time scalar.
- An i1 tensor is the byte 0 or 1 and the command buffer has no i1, so components.py and promoted.py declare it i8.
- devir.py bounds every literal load and readout scale by 2^30: Spike rounds the product through int64 and flips the sign beyond 2^63,
  RTL saturates. A scale read at run time is passed on unchanged.
- RTL: tensor bytes move only as aligned int8 rows, joined and split by 0/1 mesh weights. Do not zero-fill the accumulator through a
  shrunk load state (the zero writer reports four times the allocated bytes and trips DMACommandTracker).
- Tests: python3 -m unittest discover -s tests.
