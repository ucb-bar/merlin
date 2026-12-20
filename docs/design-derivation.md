# Derive compiler artifacts from a design

Merlin uses five authored views. `config.py` selects the build, `isa.py` supplies instruction semantics and encodings, `nums.py` supplies formats and rounding, `sw.py` supplies mappings, storage and synchronization, and `app.py` names workloads and numerical conditions. An elaborated RTL fact can corroborate a declared property such as a memory bank count or instruction decoder. See [design format](design-format.md).

| Artifact | Inputs | Check |
| --- | --- | --- |
| Target dialects and encoding tests | Instruction and tile declarations | Decode, operand constraints, and encoder agreement |
| ATen operator witnesses | PyTorch operator registry and spec numerics | Eager results, imported MLIR results, and eligible device regions |
| Application sections | Captured model graph and live tensors | Source bindings and independent expected outputs |
| Dispatch catalogs | Prepared SSA, spec, and current plan | Region legality, dependency boundaries, and a checked replay |
| RTL facts | Elaborated FIRRTL or CIRCT HW IR | Source-located facts and agreement with available spec declarations |

## Generate an OOT starter and screen ATen

```sh
SPEC=examples/designs/gemmini/spec
OOT=out/scratch/gemmini-compiler

merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed
merlin design support "$SPEC" --out out/scratch/gemmini-operators
```

Run the operator screen in the frontend environment with Merlin, PyTorch and model2MLIR installed. The generated OOT contains the target dialects, encoding tests, input contract, and conversion entry points. Implement the remaining target conversions before compiling complete programs.

## How the operator screen selects a subset

1. Inventory the installed PyTorch ATen overloads. For dense contractions, select functional, non-aliasing schemas callable with two tensors and default remaining arguments, returning one tensor.
2. On PyTorch meta tensors, retain calls with the expected matrix result shape and dtype. For Gemmini this means a strided i32 result from signed i8 operands or from their exact widening to i32.
3. Execute each candidate on the CPU and compare it with the spec-derived reference. Export and import it through model2MLIR, compare the imported computation to the same reference, and require Merlin to recognize the matching arithmetic and legal region.
4. Exercise tile and tail dimensions, batching, and positive and negative composition obligations. These include bias, ReLU and rounding, a distinct floor exit, side uses that keep an intermediate live, and shared operands.

The report records the registry size, schema candidates, rejection reasons, and checked cases separately. The binary screen covers its tested domain. Application capture supplies evidence for source operators with other signatures. For example, convolution may contribute an int8 product produced by im2col, with layout and other operations still on the host. Source-operator admission records which pieces have device candidates.

## Derive workload coverage

The application declaration selects captures and phases. Merlin traces imported SSA use/def edges, records live-ins and outputs, and groups structurally equivalent sections. Branches, shared values, and repeated occurrences retain their source bindings. Coverage reports count the occurrences and signatures actually exercised. Precision changes need separate qualification.

Use functional cases to check semantics, boundary cases, and expected refusals. Use paired performance runs to compare legal schedules and dispatch covers on the same program, toolchain, and engine. A prepared corpus and an archived study roster may contain different obligations even when their numerical tests overlap. Check those obligations before using one as a replacement.

See [proof capsules](derivation-capsules.md), [dispatch selection](dispatch-selection.md), [the numerical test generators](../src/merlin/testgen/README.md), and [the experiment-prep notebooks](../examples/tutorials/02-experiment-prep.ipynb).
