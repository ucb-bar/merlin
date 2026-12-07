---
title: Optional lowering passes — list, select, copy
kind: guide
status: current
owner: compiler
last_verified: 2026-12-06
related: [model_lowering, whole_model_on_accelerator, extending_the_stack]
code_refs: [src/merlin/llvmlower/optional_passes.py,
            src/merlin/llvmlower/repeated_pointwise.py,
            src/merlin/llvmlower/tensor_provenance_cse.py,
            src/merlin/llvmlower/int_softmax_table.py,
            src/merlin/llvmlower/normalization_reassociation.py,
            src/merlin/llvmlower/passes_xdsl.py,
            src/merlin/compile/command.py,
            src/merlin/perf/whole_model_builder.py]
---

# Optional lowering passes

Merlin's optional transforms expose explicit defaults and controls. They derive eligibility from
IR semantics, shapes and declared capabilities. Merlin owns reusable algorithms; target-specific
extensions belong in out-of-tree packages. `merlin.llvmlower.optional_passes` is the one list of them. For each pass it records
the stage it acts in, whether it is exact, its default, and what it changes in the program.

## List them

The [shared scalar host guide](shared_host_optimizations.md) describes automatic
composition, historical recipe coverage and APIs available to compiler generators.

```bash
merlin-compile --list-passes          # a table
merlin-compile --list-passes --json   # the same rows as data, with the switch each one maps to
```

`exact` means bit-identical output on every input the original program defines. `numerics-changing`
means a different numerical model, graded against its own reference.

## Select them

| where | how |
|---|---|
| `merlin-compile` | `--pass NAME` (repeatable), `--no-pass NAME` for one that is on by default |
| whole-model builder (a launch config's `build_options`) | `lowering_passes: [NAME, -NAME]` |
| any process | `MERLIN_PASSES=NAME,-NAME` |

All three set `MERLIN_PASSES`. The lowering reads it wherever it decides, including in the child
processes that lower, so the same spelling reaches every path. With no selection, every pass keeps
its default and the emitted code is unchanged. A selection is recorded with the result:
`lowering_passes` in a `merlin-compile` result, and `notes.lowering_passes` in a builder record. Host
object caches key on it, because the open-model lowering identity digests every `MERLIN_*` switch.

A pass marked `capture` acts while the model is captured, so it cannot be selected at compile time.
Name it in the capture variant instead (for example `quant_integer_nonlinear: true` in a descriptor's
`claim_objective_variants`).

## What a pass maps to

Each entry names the switch that already existed, and selecting it flips that switch:

* a **lowering feature** (`merlin.llvmlower.impr_features`), added to or removed from the feature set
  `lower_to_llvm_ir` builds;
* a **`MERLIN_*` variable** (`MERLIN_FUSION_GUARD`, `MERLIN_SINK_DEALLOCS`, `MERLIN_STATIC_ARENA`,
  `MERLIN_LAYER_NORM_CHUNKED_SUMS`). An
  explicit selection wins over the variable, which still works on its own for A/B builds;
* a pass of the **integer datapath** (`merlin.llvmlower.quant_passes`), added to or removed from the
  set `apply_quant` runs.

## Automatic host destinations

`automatic-host-destinations` defaults on for the supported serial host route.
It forwards a closed pointwise producer into a fresh padded destination,
initializing only the exterior. Unknown effects, observed intermediates,
unsupported regions and exhausted growth/index budgets retain the original
source. The actual emitted region partition and scalar body are checked before
ordinary bufferization. Use `--no-pass automatic-host-destinations` for a paired
control. See [inputs, guarantees and fallback](../reference/host_tensor_destinations.md).

## Automatic host integer rounding

`automatic-host-rounding` selects a compact exact LLVM rounding intrinsic for
closed bounded integer observations after source destination selection. It
retains source scaling, numerical order and other observations, and leaves
unsupported execution/effect contracts on their original route. Use
`--no-pass automatic-host-rounding` for a paired control. See the
[inputs, checks and supported scope](../reference/host_integer_rounding.md).

## Exact preparation before repeated broadcasts

`prepare-repeated-pointwise` defaults off. The ordinary whole-model preparation
stage tracks an explicit identity broadcast through static row-major tensor
reshapes and transposes. A pure pointwise body moves to the smaller repeated
domain only when every input has the same coordinate relation or omits that
dimension. Stored parameter/buffer scales may participate only after their
complete words match the repeated pattern under the original bundle binding.
Runtime inputs, differing scale words, output-initializer reads, strict FP,
fast-math and unknown scalar effects retain the original path.

Every division, rounding, clamp and cast keeps its original type and scalar
order; division is never replaced with reciprocal multiplication. Public entry
types and other live uses remain intact. `repeated_pointwise/report.json`
records source/output identities, exact stored spans, and removed scalar
evaluations, and joins the ordinary bare-metal compilation recipe. These are
structural observations; complete numerical gates and target timing remain
independent. Select `--pass prepare-repeated-pointwise` for an explicit paired
experiment, or use `MERLIN_PREPARE_REPEATED_POINTWISE=1` in its build environment.

## Pure tensor CSE

`pure-tensor-cse` defaults on. It merges identical `linalg.generic` operations
(elementwise and reductions) and `linalg.reduce` operations over the same SSA
operands. It also merges the exact views, constants and integer-to-float casts
that `share_exact_tensor_preparations` already merges. A match needs:

* static positive shapes and no tensor encoding;
* identical indexing maps, iterator types and attributes, ignoring only `prov.*`,
  whose records are unioned on the kept operation;
* a scalar body of only `Pure` `arith`/`math` operations and `linalg.index`;
* for an all-parallel generic, an unread `tensor.empty` seed;
* for a reduction, which reads its seeds, seeds that hold the same value: the
  same SSA value, or the same scalar filled or splatted into a static tensor.

A value that another operation writes into is never shared: a linalg destination
(`outputs`, or `init` on reduce and broadcast) or a tensor insert destination.
Two writers of one shared value would force bufferization to copy it. Fills are
therefore not merged, and a merged reduction leaves its seed for the host
pipeline's `canonicalize` to remove.

`strictfp` on the operation, in its body or on its function refuses the merge.
If two duplicates are both returned directly, they stay separate, because the
output conversion cannot return one tensor twice. A shared producer of
distinct returned values still merges.

When several contractions read one activation, core's dynamic int8 preparation
builds one scale chain per contraction. The pass collapses the per-row maximum
of |x|, the scale, the inverse scale and the quantizer into one copy. It also
collapses the per-row minimum and maximum `linalg.reduce` pairs that captures
compute once per consumer.

It runs in two places:

* **Whole-model preparation,** after the quantization policy binds the prepared
  source and before outlining, matrix or device routing read it. Placement then
  sees one producer where a frontend emitted one per consumer.
  `tensor-cse-before-routing.json` records the rewrites.
* **Host lowering,** in `stats["tensor_preparation_cse"]`.

The default leaves no trace when nothing merges: no receipt, file, audit stage
or stats entry, so such a build is byte-identical to one made without the pass.
It also leaves these routes on their original source:

| route | where the reason is recorded |
|---|---|
| exact device selection, static or built catalogs, an offload selection, connected-spatial or quantized-sum routes | nowhere by default; an explicit selection's receipt records `exact_source_selection` |
| complete-group or sibling-source routing | nowhere by default; an explicit receipt records `routed_during_preparation` |
| a caller `prepared_model_transform`, or a device `prepared_transform` or `post_offload_transform` | nowhere by default; an explicit receipt records `caller_source_transform` |
| a source the xDSL parser cannot read or verify (textual and stock routes read it without xDSL) | `pure_tensor_cse_default_skipped`: `unparsed_source` |
| vector, parallel or scheduled host lowering | `pure_tensor_cse_default_skipped`: `non_serial_host_route` |
| source optimizations, recomputation, graph optimizations, descriptor results or borrowed calls | `pure_tensor_cse_default_skipped`: `exact_source_binding` |

Selecting `share_pure_elementwise_tensor_computations` applies the rule on every
host route, even when the default is opted out. An explicit selection always
writes its receipt, and a source it cannot read is an error. Opt out with
`--no-pass pure-tensor-cse`, `MERLIN_PASSES=-pure-tensor-cse` or
`MERLIN_PURE_TENSOR_CSE=0`.

## int-softmax-table

A capture made with integer nonlinears spells softmax per element: a fixed exponent grid index, an
integer exp, a 64-bit floor division, an i64 row sum, then the next contraction's per-row int8
quantization of the probabilities. `int-softmax-table` (`merlin.llvmlower.int_softmax_table`)
restructures that in the captured IR before the lowering pipeline runs, so the capture itself is
unchanged:

* the numerator becomes a read of a table, evaluated at compile time with the IR's own integer
  semantics;
* the clamp's upper bound, which never binds, is dropped, and its lower bound becomes a
  compare-and-select;
* the row sum is accumulated in i32 when it cannot overflow;
* the probabilities are quantized once per row, on their candidate values;
* the attention scale moves before the reshape that hid it from fusion.

It matches the structure only. Anything that differs is left as it was, and the build prints the
reason (`int_softmax_table_report.json` beside the lowered IR). `merlin/tests/ir/test_int_softmax_table.py`
runs the captured and the rewritten modules on the same inputs and requires identical bits. It covers
the table at every grid index, the softmax alone, and two whole int8 attentions, including flat rows
whose quantization scale clamps to its eps. The fixtures live in `merlin/tests/data/int_softmax_table/`.

## layer-norm-chunked-sums

A LayerNorm's row sum is one long chain of f32 additions. `layer-norm-chunked-sums`
(`merlin.llvmlower.normalization_reassociation`) splits the row into contiguous 32-element chunks, sums
each chunk into a fresh `+0.0` partial, and sums the partials. It runs in the lowering's xDSL
preprocessing, after the quantization rewrite and before the module is handed to upstream MLIR.

It is **numerics-changing**. Selecting it is the explicit permission for two things the source does not
grant: reassociating those additions, and assuming the intermediates stay finite. A partial sum that
overflows in one order may stay finite in another, and NaN payloads and exception order are not
preserved. Grade a build that selects it against its own reference.

It matches structure only. A `linalg.reduce` is rewritten only when its provenance names the operation
kind `layer_norm`, it adds f32 values over the innermost axis, that axis has a static extent of at
least two chunks and divisible by the chunk, and its initial value is a `+0.0` splat. Every other
reduction is left byte-identical. The rewritten reduction and its new partial-sum generic carry
`merlin.normalization_reassociation`, so a second application finds nothing. When the lowering
records a source transform map, the reduction owns the operations the rewrite adds.
`merlin/tests/ir/test_normalization_reassociation.py` checks the scope, both permissions, the default-off
seam, and that the rewritten sum equals the source sum on inputs whose partial sums are exact.

## Adding one

1. Write the transform so that it matches structure only, and so that a build which does not select
   it is byte-identical to one made before it existed.
2. Register it as one of the switches above.
3. Add an `OptionalPass` entry. Give it an honest `exactness`: if you claim `exact`, add a test that
   runs the original and the rewritten program on the same inputs and compares the bits.
4. `merlin/tests/ir/test_optional_passes.py` checks that every entry names a real switch.
