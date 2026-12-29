# Derive compiler artifacts from a design

Start with a [validated spec](design-format.md). Merlin can generate a dialect and test it against the spec before a backend exists. A separate run must show which operations the compiler actually executes on the device.

```text
ISA + encodings ───────────► dialect and encoding tests
numeric rules + mappings ──► PyTorch probes ──► CPU reference
application graph ─────────► live sections ──► candidate regions
RTL ───────────────────────► CIRCT facts ────► checks on declared limits
```

## Generate an OOT starter and screen ATen

Use the frontend environment with PyTorch, model2MLIR and Merlin. Choose fresh output paths.

```sh
SPEC=examples/designs/gemmini/spec
OOT=out/scratch/gemmini-compiler

merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed --author-lowering --split-pipeline
merlin design support "$SPEC" --out out/scratch/gemmini-operators
```

The [starter](oot-repository-format.md) contains dialect definitions and empty conversion hooks. Open the operator report's `README.md` and follow a case into `tests/case-*/`.

| File | What to check |
| --- | --- |
| `registry.json` | Which overloads the installed PyTorch exposes |
| `support.json` | Signature, numerical result, matched regions and refusal reasons |
| `program.py`, `program.pt2`, `tensors.npz` | Source call, exported graph, inputs and expected outputs |
| `program.mlir`, `candidates.json` | Imported computation and legal regions |
| `interface.mlir`, `placement.json` | Which regions reached the interface, when lowering succeeded |

## How the operator screen selects a subset

The [registry search](../src/merlin/testgen/support/registry.py) names no operator. The [generator](../src/merlin/testgen/support/generate.py) checks and writes what it finds.

1. Inventory the installed PyTorch ATen overloads. Keep every dispatcher operator that mutates nothing and returns only tensors.
2. Fill the arguments from schema types, defaults and probe shapes that cross the design's tile edge. The PyTorch meta device decides which combinations are legal. Running each accepted call under autograd records the operators that it and its gradient call, with arguments that agree.
3. Try each call on the narrowest signed integers that a local memory holds, widened to the accumulator format, and as a quantized call (binary32 inputs, then a rounded and saturated integer result). With `--bundle`, the calls that the captured workload makes are tried as well. A call that turns each integer into one float also runs with PyTorch's own float result, and between two float tensors. Each matched call is tried once more with every input empty and with one input empty.
4. Execute the call on the CPU, import it through model2MLIR, and decode it. A match needs a declared `region_mappings` row or a matrix mapping. PyTorch, the interpreted MLIR and, for a region, the design reference must return the same bytes. A result may also be `int64`, which PyTorch returns when it adds narrow integers. A sum of accumulator-wide integers has to name a declared result type, because its `int64` result fits no accumulator. A call without an integer CPU kernel is computed in binary64, and is kept only if every value is a whole number below 2^53.
5. Keep a call only if it shows something new: its operator, a kind of computation, a way of writing one, or a hardware limit. Each mapping also gets a call that overfills each local memory and one whose running sum passes the partial-sum width. Number arguments include zero, a negative whole number and 0.1, which have to round, a tiny and a huge number, which make a result zero or saturate it, and a large whole number. For each mapping that can rescale its sums, and for each kind of sum, one program rescales and saturates a sum of the mapping and feeds it to a sum of that kind. Exercise matrix mappings at tile, tail and batched shapes with positive and negative composition obligations. Emit each region row's own programs: every exit, the least and greatest term counts, tile and tail shapes, and a refusal just past each bound.

With `--seed N`, the cases are random calls of the matched overloads instead: other shapes, numbers and input values. The same seed gives the same cases. Use a seed that no compiler author has seen for a final grade.

The report lists every overload with its matching calls or the reason from the furthest stage it reached. Operators are an output of the search. `MERLIN_CPUS` sets the number of worker processes. Source-operator admission records which pieces have device candidates.

### How a matrix equation becomes a convolution test

For each output position `o` and filter tap `t`, the input coordinate is
`o * stride + t * dilation - padding` on each spatial axis. Positions outside
the input supply zero. Each group reduces over its input channels and taps.

```text
M = batch × product(output spatial dimensions)
K = input channels per group × product(kernel dimensions)
N = output channels per group

(M × K) patches · (K × N) weights → (M × N) results per group
```

The [window reference](../src/merlin/testgen/support/windows.py) gathers these patches and evaluates the declared MAC, partial accumulation and raw readout. It adds bias separately when present. This checks the indexing and arithmetic without prescribing how a backend implements the window. The integer proof bounds the panel and full sum over all signed byte values. Its current scope is signed i8 inputs with i32 accumulation and raw output. Floating and block-scaled reductions need their own rounding and packing proofs.

For example, a 9 × 9 input with three channels, four 3 × 3 filters, unit padding and stride two gives `M=25, K=27, N=4`. The search reads the window from the schema's argument names (input, weight, bias, stride, padding, dilation, groups). In `support.json`, check `window.signed_dot` for the proof, `eager_exact` and `mlir_exact` for numerical results, and `source_regions` and `window_dispatches` for the selected placement. A window with more than 2^18 products keeps PyTorch's results as its reference. `unproved_windows` lists the window overloads without any mapping and says why. The CLI reports obligations and window observations separately. The latter do not gate the obligations.

```sh
merlin design support "$SPEC" --repository "$OOT" --out out/scratch/compiler-operators
```

This optional manifest check applies to the calls that a matrix mapping executes. It reads the compiler’s plan, forms and schedules without executing backend code. A compiler may accept `dispatch` and exclude `direct_convolution`. Such a program can return exact values on the host. The connected qualification suite also requests a direct window crossing a reduction tile boundary. The schedule and mapping must occur together on an emitted dispatch. An outlined direct window still leaves the choice of explicit commands or a hardware sequencer to the backend. See [Gemmini’s sequencers](../examples/designs/gemmini/spec/isa.py) and [controller equations](../examples/designs/gemmini/spec/sw.py) for the distinct state, traffic and issue semantics needed to check a hardware launch.

## Derive workload coverage

Pass `--bundle PATH` to include a captured application. Follow each section's input definitions, output users and repeated occurrences. If a branch consumes an intermediate, a fused region must preserve that value.

Keep numerical checks, expected refusals and timing pairs separate. An exact tile and a tail can share an arithmetic proof while exercising different address calculations. Compare schedules on identical inputs, builds and engines.

[Proof capsules](derivation-capsules.md) · [Dispatch selection](dispatch-selection.md) · [Test generation](../src/merlin/testgen/README.md) · [Notebook 02](../examples/tutorials/02-experiment-prep.ipynb)
