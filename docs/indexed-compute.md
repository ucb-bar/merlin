# Matching a mathematical machine

An architect specifies which tensor values an instruction can produce. Merlin compares those equations with a program and generates CPU witnesses. A compiler author chooses a legal implementation, including how to tile the computation, where to store values and what to issue.

```text
nn.Module / torch.* / aten.*      model2MLIR             design
            │                         │                     │
     functional export         verified SSA, maps     equations, ports,
            │                  and scalar bodies      forms and edges
            └───────────────┬─────────┘                     │
                      source equations              instruction descriptors
                            └─────────────┬─────────────────┘
                            bounded equivalence search
                                          │
                           candidates and handoffs
                                          │
                               compiler selections
                                          │
                    CCA compares declared and issued forms
```

## Declare the computation once

For a direct filter instruction, specify the logical window. The reduction axes are ordered.
The exact policy means integer arithmetic without intermediate rounding or overflow.
The sample domain below fits a signed 32-bit accumulator because even the sum of
27 products of magnitude 16,384 is bounded by 442,368.

```python
from merlin.contracts.architecture import Compute
from merlin.contracts.indexed import Axis, Equation, Tensor, max_zero, sum_over
from merlin.contracts.kernels import Kernel

n, f, y, x = Axis("n", 1), Axis("f", 4), Axis("y", 7), Axis("x", 7)
c, r, s = Axis("c", 3), Axis("r", 3), Axis("s", 3)
image = Tensor("image", (1, 3, 9, 9), "int8")
weight = Tensor("weight", (4, 3, 3, 3), "int8")
acc = Tensor("acc", (1, 4, 7, 7), "int32")
out = Tensor("out", acc.shape, "int32")

window = Equation(
    acc[n, f, y, x],
    sum_over((c, r, s), image[n, c, y + r, x + s] * weight[f, c, r, s]),
    "exact",
)
lanes = Equation(out[n, f, y, x], max_zero(acc[n, f, y, x]), "exact")

filter_unit = Kernel("window", window, "FILTER", ("bytes", "bytes"), "words")
activation = Kernel("rectify", lanes, "RECTIFY", ("words",), "words")
compute = Compute(indexed=(filter_unit, activation))
flow = filter_unit.engine("stream").feeds(activation.engine("lanes"))
```

Place the equations and their policies in `nums.py`. Bind them in `sw.py` to forms from
`isa.py` and storage from the machine description. Return `compute` and `flow` from
the architecture's `compute()` and `dataflow()` methods. A machine with only a filter
can use `Compute(indexed=(filter_unit,))` and omit the edge. No ATen list or matrix
engine is required. Use these full-tensor signatures only if the instruction
actually implements the declared tensor instance. A multi-instruction schedule
needs separate evidence.

The public primitives include affine indexing, direct reads, addition, subtraction,
multiplication, `max_zero`, `sum_over` and `max_over`. A direct read can express a
permutation. Definition checks include rank, index bounds, axis coverage and
consistent tensor uses. A validated design checks the form, storage, signed port
formats and individual memory bounds. Simultaneous capacity, physical layout,
resource conflicts and completion require scheduling evidence.

## Check the specification

Run the following from a checkout with the `spec`, `test` and `float-reference`
extras installed. The first command checks the six authored files, types,
controller equations and DMA effects for each bundled design. The portable
suite includes independent designs, numerical controls and allocation tests.

```sh
for spec in examples/designs/*/spec; do
    merlin design lint "$spec" --python --effects || exit 1
done
python -m tests.ci portable
```

## Reproduce

Use the repository test environment with PyTorch, model2MLIR and xDSL available.
Run from the repository root and choose a fresh output directory. Load only trusted
PyTorch programs and design packages.

```sh
out=out/tools/testgen/indexed-example
python -m tests.integration.contracts.test_math_machine "$out"
spec="$out/filter-vector/spec"
merlin design match "$spec" "$out/block.pt2" --out "$out/matches.json" \
    --egraph "$out/egraph.mlir"
merlin design support "$spec" --out "$out/recheck"
MERLIN_DESIGN_SPEC="$spec" python -m pytest -q "$out/recheck/tests/test_support.py"
```

The [runnable example](../tests/integration/contracts/test_math_machine.py) builds
four independent instruction sets in memory and saves machine-generated snapshots.
It checks a product, a pointwise operation and a block returning both the raw
convolution and its rectified output.

| Machine | Product | Block | Standalone activation |
| --- | --- | --- | --- |
| Array | Product | No direct match | None |
| Filter | None | Window | None |
| Vector | None | Rectification | Rectification |
| Filter with vector | None | Window and rectification, one handoff | Rectification |

Matching a supplied program and generating a program from a declaration
have different coverage. For example, a row-wise `max_over` can match an
exported `torch.amax` even when the inverse generator returns `probe_refused`.
A standalone instruction can match without a declared engine path. In that
case extraction reports `missing_dataflow`. Do not add a fictitious hardware
handoff to obtain a cover.

A block match can be partial. The vector alone can consume a value supplied by
another engine or the host. The connected machine must still return the raw
convolution because it escapes the proposed region. Removing the edge leaves
both individual matches and removes the handoff.

## Read the evidence

* `summary.json` separates equation checks and program matches. `suite/` contains
  CPU inputs, expected tensors and per-equation checks using Python integer loops
  and independently evaluated NumPy index maps.
* `support/support.json` records generated probes. A checked indexed case agrees
  with eager PyTorch, exported replay and interpreted MLIR. Both the graph and
  MLIR must match the intended binding. Each case saves the program, tensors,
  MLIR, `math.json`, `egraph.mlir`, `candidates.json` and placement evidence.
  `numerical_contracts` in the report shares mapping digests with TestGen's
  qualification catalog and CCA's frozen ISA candidates. The digest covers
  referenced arithmetic, formats, policy, table hashes and the resolved tile
  representation. In particular, packed codebook storage and lane precision
  are observable. A missing tensor ABI means the representation is unresolved.
* `egraph.mlir` contains the verified xDSL graph used for matching. Its
  `indexed.sites` and `indexed.classes` attributes follow the yield order.
  A class can own several alternative terms. Applications of local laws and
  congruence merges are recorded under `equalities` in the JSON report.
  A source-size cutoff occurs before graph construction and produces only JSON.
* `block.json` records normalized source values, equations, equalities, matches,
  refusals and handoffs. `block.mlir.json` reads the MLIR independently. The
  compiler discovery API exposes this result as `indexed_candidates`, separate
  from executable regions. `product_candidates` can carry pending tiling,
  storage and window-indexing obligations for an existing matrix capability.
  The signed panel equation is derived from the reduction proof and the
  mapping's logical axes. Compare `panel.source_matches` with the obligations
  for tails, seed handling, accumulation across panels and transpose.
* `fusion_candidates` follows declared engine edges through chains, forks and
  joins. Each `handoffs` entry identifies the producer, consumer, input port
  and storage. A region may have multiple outputs. A value used by an opaque
  operation or returned by the caller must remain visible. Every internal
  edge must agree with the same choice of term, engine and port storage.
* `resident_result_bounds` counts only live results. The stronger `allocation`
  includes immutable inputs, rounds to address units and records concrete
  offsets. A separate interference checker validates the assignment. This
  model assumes serial execution, dense storage and no in-place writes.
  `no_first_fit` leaves other layouts and orders open. `unknown_geometry`
  prevents a storage claim.
* The equation digest includes the domain, maps, repeated inputs, operand types,
  output type and policies. Axis and tensor names can change. Use
  `merlin.tools.cca.equations.declarations(design, report, selected)` with explicit
  `(site, mapping, term)` choices from a trusted report. Supply the rows as
  `compiler.math_matches` on the lift. `cca-control.json` deliberately omits the
  second issue in a synthetic event stream. A matching form establishes only
  that a candidate occurred. It cannot assign that issue to a particular source
  site or attest to the operands, correctness or speed of a binary.

## Compare alternatives before lowering

`extraction` works backwards from the observable indexed results. It picks
compatible groups and single instructions until all required operands are
supplied. A direct contraction can bypass an unobserved multiply and view.
Returning the intermediate makes it a separate obligation. A cover must admit
a serial dependency order, satisfy declared completion prerequisites in that
order and have a checked assignment for every group.

The [fork and join test](../tests/unit/compiler/test_indexed_extraction.py)
uses four-byte vectors. Its declared edges form a diamond.

```text
           b = a
         /       \
x → a = ReLU(x)    d = b + c
         \       /
           c = a - y
```

| Dispatches | Boundary bytes | Local bytes reserved |
| ---: | ---: | ---: |
| 1 | 12 | 20 |
| 2 | 28 | 16 |
| 3 | 36 | 12 |

A boundary transfer counts each input or output once per storage in a group.
Reservation is the largest occupied end offset per storage across groups, in
bytes. A plan dominates another if it costs no more on every axis and strictly
less on some axis. `frontier` keeps all nondominated plans, including distinct
terms that tie. The table shows distinct costs. With only 16 bytes the first
row drops out. Actual traffic can depend on tiling, layout, reuse and spilling.
A low cost here does not establish a speedup.

The compiler can explicitly select a cover and pass it to CCA.

```python
from merlin.tools.cca.equations import plan_declarations

# selected_id comes from the compiler's choice among extraction.frontier.
rows = plan_declarations(design, report, selected_id)
```

The ID binds the design, source equations and ordered groups including their
allocations. `plan_declarations` checks it against the trusted search and
rechecks the instruction and equation identities. Use the rows in
`compiler.math_matches`. A plan covers only the indexed equations in the
report. Check source refusals before making a claim about the whole program.

## Replay compiler evidence

Run the following on an evaluator-owned paired measurement directory, using
the matching MLIR toolchain. The report path must be new.

```sh
merlin design qualify-dispatch "$spec" "$measurement" --out "$out/replay.json"
```

For each arm Merlin checks the prepared program, design and interface hashes,
recomputes host schedule and specialized dispatch proofs from the saved IR,
and checks for each bound symbol in an executable section of the measured
ELF. It checks successful evaluator receipts against the pinned engine,
counter scope, cycle count, ELF, input capture and harness. It reports
`paired`, `identical_binary` or `refused` with reasons. A missing arm or
disagreement returns a nonzero status.

This reader supports the outlined LLVM/ELF route with counter-window receipts.
It runs no candidate code. It relies on the evaluator archive for numerical
execution and build provenance. The symbol check cannot reproduce a link or
attribute a dynamic instruction to an equation. A historical speedup compares
the two archived compilers. Attributing it to an extracted plan requires a
separate experiment that records the chosen ID and changes only that choice.

## Scope and refusal

The two frontends have different coverage. Functional export recognizes selected
ATen overloads, including linear decompositions, reductions, permutations and
convolution geometry. A floating decomposition retains its source site. Splitting
a rounded operation requires an additional numerical argument. Mutation blocks
matching. Dynamic shapes, unsupported consumers, padding and grouped windows
can produce explicit gaps. The MLIR reader currently checks signed byte
contractions into zero-initialized i32 accumulators and the signed select form of
i32 ReLU. Its decisions use maps and scalar operations independently of provenance.

Merlin uses xDSL's EqSat interpreter, operation cache and class repair for
both indexed expressions and readout order. See [equality saturation](equality-saturation.md).
The search merges equivalent subexpressions and checks congruence. It can remove
an identity, exchange integer products or sums with their operand maps, collapse
repeated pointwise integer ReLU, and compose an exact widened byte product into
its consuming reduction. Composition substitutes affine reads and preserves
reduction order. A wrapping byte product fails this guard. These local proof
edges have no external proof certificate.

`complete` means the bounded indexed search finished. Check `refusals`,
`integer_lowering_complete`, coverage per site and `device_execution` separately.
The default bounds are 2,048 nodes, 12 iterations, 16,384 checks and 1,000 ms
for saturation. Handoffs use the remaining time and check allowance, with
work recorded in `dispatch_checks`. Extraction uses the remaining allowance and
reports its own `checks`, `complete` and `limit`. The CLI reports a cutoff
in either search. Neither loading
a program nor executing numerical probes is timed by the saturation clock.
A cutoff reports `limit` and the CLI returns a nonzero status.

CPU equation witnesses cover bounded signed int8 and int32 cases under exact
or final wrap policies. Inverse PyTorch probe generation currently tries matrix,
direct window and rectification expressions plus connected pairs. An unsupported
probe reports the gap. Additional operations require independently checked
source semantics.

For BF16 lanes, Merlin derives functional pointwise calls from the installed
ATen inventory. It screens up to 8,192 compositions of at most two call levels
on 154 representative words. These scores prioritize validation. Only the
full comparison on all 65,536 words can establish unary equality. The default
limit of 128 full comparisons includes direct calls. `lanes.json` records both
limits and any truncation. Inspect each match's guard, raw digest, counterexample,
PyTorch version and CPU capability. Whole-domain agreement on that invocation
does not transfer automatically to a different runtime, dtype, reduction or
device. Binary and row probes record deterministic edge cases, seeded samples,
counterexamples and counts on finite inputs. A single mismatch refutes an
unconditional match. Sample agreement never authorizes an equality rewrite.
The lane screen is separate from integer saturation.

For mixed products, `mixed.json` compares a logical CPU calculation with
an independently evaluated virtual tile on the encoded operand bytes. The
generator samples normal operands with magnitudes in [1,4), optional power
of two scales with exponents from −2 to 2 and K up to 64. It records the
policy and ABI digest, seed, input and output hashes, mismatch count and
first counterexample. A `sampled` result also requires a changed rounding
rule to disagree. Run the generated pytest suite with `MERLIN_DESIGN_SPEC`
to replay both numerical reports. A passing tile check leaves the quantizer,
window indexing and end-to-end compiler obligations open. The support
command retains its nonzero status for missing operator-level generators.
