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

The [registry screen](../src/merlin/testgen/support/registry.py) tries two routes.

* **Binary calls.** Select nonmutating, nonaliasing schemas with two tensor arguments, defaults for the rest and one tensor result. On meta tensors, check the expected shape, layout and dtype. Gemmini's signed-byte inputs can also be widened exactly to i32. A matrix product must return a strided i32 matrix, with matching batch dimensions.
* **Family probes.** Supply the additional arguments an overload needs. For example, `addmm` needs a bias, `mv` takes a vector and `conv2d` takes a rank-four image. These calls come from an explicit set of signatures. The screen cannot establish support for every parameter combination.

The [generator](../src/merlin/testgen/support/generate.py) compares eager, exported and imported results, then checks which source operations map to legal regions. A recognized product inside a convolution can still leave packing and other operations on the host. Check the execution trace before counting device work.

## Derive workload coverage

Pass `--bundle PATH` to include a captured application. Follow each section's input definitions, output users and repeated occurrences. If a branch consumes an intermediate, a fused region must preserve that value.

Keep numerical checks, expected refusals and timing pairs separate. An exact tile and a tail can share an arithmetic proof while exercising different address calculations. Compare schedules on identical inputs, builds and engines.

[Proof capsules](derivation-capsules.md) · [Dispatch selection](dispatch-selection.md) · [Test generation](../src/merlin/testgen/README.md) · [Notebook 02](../examples/tutorials/02-experiment-prep.ipynb)
