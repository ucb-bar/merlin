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
* `fusion_candidates` extends compatible pairs along declared engine edges.
  Every extension keeps the same intermediate term, port storage and engine.
  The result lists escaping outputs and logical lifetimes. Resident storage
  assumes distinct densely packed results with inputs retiring before outputs.
  A peak above capacity rules out that residency assumption. A peak below it
  still leaves aliasing, banking, external inputs and in-flight work to check.
  See the [four-stage example](../tests/unit/compiler/test_indexed_chains.py).
* The equation digest includes the domain, maps, repeated inputs, operand types,
  output type and policies. Axis and tensor names can change. Use
  `merlin.tools.cca.equations.declarations(design, report, selected)` with explicit
  `(site, mapping, term)` choices from a trusted report. Supply the rows as
  `compiler.math_matches` on the lift. `cca-control.json` deliberately omits the
  second issue in a synthetic event stream. A matching form establishes only
  that a candidate occurred. It cannot assign that issue to a particular source
  site or attest to the operands, correctness or speed of a binary.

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
work recorded in `dispatch_checks`. Neither loading
a program nor executing numerical probes is timed by the saturation clock.
A cutoff reports `limit` and the CLI returns a nonzero status.

CPU equation witnesses cover bounded signed int8 and int32 cases under exact
or final wrap policies. Inverse PyTorch probe generation currently tries matrix,
direct window and rectification expressions plus connected pairs. An unsupported
probe reports the gap. Additional operations require independently checked
source semantics.

For BF16 lane tables, `lanes.json` screens at most 128 ATen expressions against
all 65,536 input words. Inspect each match's guard, raw digest, counterexample,
PyTorch version and CPU capability. Whole-domain agreement on that invocation
does not transfer automatically to a different runtime, dtype, reduction or
device. Binary and row probes record deterministic edge cases, seeded samples,
counterexamples and counts on finite inputs. A single mismatch refutes an
unconditional match. Sample agreement never authorizes an equality rewrite.
The lane screen is separate from integer saturation.
