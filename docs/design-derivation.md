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

The [registry screen](../src/merlin/testgen/support/registry.py) tries three routes.

* **Binary calls.** Select nonmutating, nonaliasing schemas with two tensor arguments, defaults for the rest and one tensor result. On meta tensors, check the expected shape, layout and dtype. Gemmini's signed-byte inputs can also be widened exactly to i32. A matrix product must return a strided i32 matrix, with matching batch dimensions.
* **Family probes.** Supply the additional arguments an overload needs. For example, `addmm` needs a bias, `mv` takes a vector and `linear` takes output-major weights. These calls come from an explicit set of signatures. The screen cannot establish support for every parameter combination.
* **Window products.** Match functional ATen schemas by the input, weight, bias, stride, padding, dilation and group arguments. The stride signature gives the spatial rank. For the variable-rank form, sample two dimensions with transposition disabled. A proposed signature can fail even in eager PyTorch.

The [generator](../src/merlin/testgen/support/generate.py) compares eager, exported and imported results, then checks which source operations map to legal regions. A recognized product inside a convolution can still leave packing and other operations on the host. Check the execution trace before counting device work.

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

For the strided probe, a 9 × 9 input with three channels, four 3 × 3 filters, unit padding and stride two gives `M=25, K=27, N=4`. In `support.json`, check `window.signed_dot` for the proof, `eager_exact` and `mlir_exact` for numerical results, and `source_regions` and `window_dispatches` for the selected placement. The CLI reports binary obligations and window observations separately. The latter describe individual witnesses and do not gate binary obligations.

```sh
merlin design support "$SPEC" --repository "$OOT" --out out/scratch/compiler-operators
```

This optional manifest check applies to operator-family probes. It reads the compiler’s plan, forms and schedules without executing backend code. A compiler may accept `dispatch` and exclude `direct_convolution`. Such a program can return exact values on the host. The connected qualification suite also requests a direct window crossing a reduction tile boundary. The schedule and mapping must occur together on an emitted dispatch. An outlined direct window still leaves the choice of explicit commands or a hardware sequencer to the backend. See [Gemmini’s sequencers](../examples/designs/gemmini/spec/isa.py) and [controller equations](../examples/designs/gemmini/spec/sw.py) for the distinct state, traffic and issue semantics needed to check a hardware launch.

## Derive workload coverage

Pass `--bundle PATH` to include a captured application. Follow each section's input definitions, output users and repeated occurrences. If a branch consumes an intermediate, a fused region must preserve that value.

Keep numerical checks, expected refusals and timing pairs separate. An exact tile and a tail can share an arithmetic proof while exercising different address calculations. Compare schedules on identical inputs, builds and engines.

[Proof capsules](derivation-capsules.md) · [Dispatch selection](dispatch-selection.md) · [Test generation](../src/merlin/testgen/README.md) · [Notebook 02](../examples/tutorials/02-experiment-prep.ipynb)
