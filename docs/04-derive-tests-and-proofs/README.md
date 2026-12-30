# Derive tests and proofs

After this page you can generate a starter compiler repository from a design, and a report of the PyTorch operators it can compute.

Both come from the design alone, before any compiler code exists. You need PyTorch and model2MLIR.

## Generate a starter

```sh
$ SPEC=examples/designs/gemmini/spec
$ OOT=out/scratch/gemmini-compiler
$ merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
    --design "$SPEC" --input merlin.placed --author-lowering --split-pipeline
$ ls "$OOT"
README.md  conversion  dialect  experiment  global-opt  merlin-oot.json  pyproject.toml  runtime  tests  tools
```

This is the [repository of an OOT compiler](../07-out-of-tree-compilers/README.md): generated dialect definitions and tests, and empty conversion hooks for the compiler author to fill. To build the generated dialects against an installed MLIR:

```sh
cmake -G Ninja -S "$OOT/dialect/isa" -B "$OOT/build/dialects" -DMLIR_DIR="$MLIR_DIR"
cmake --build "$OOT/build/dialects"
MACHINE_OPT="$OOT/build/dialects/machine-opt" python -m pytest -q "$OOT/tests/machine"
```

## Screen the operators

```sh
$ merlin design support "$SPEC" --out out/scratch/gemmini-operators
$ ls out/scratch/gemmini-operators/tests/case-000
candidates.json  egraph.mlir  math.json  placement.json  program.mlir  program.pt2  program.py  tensors.npz
```

The screen walks the functional operators of your installed PyTorch. It runs each candidate on small inputs, exports it, lowers it through model2MLIR and compares the three results. Then it asks which lowered operations match a mapping of the design.

In a case directory, `program.py` is the source call and `tensors.npz` holds a witness, a concrete input with its expected output. `candidates.json` lists the regions, the parts of the program that match a mapping, and the reason for each refusal. `support.json` has one entry per case. This one is from [a design with one computation](../01-describe-a-design/example-design-with-one-computation.md):

```sh
$ jq -c '.cases[0] | {overload, mapping, eager_exact, export_exact, mlir_exact, status}' support.json
{"overload":"aten.amax.default","mapping":"row_peak","eager_exact":true,"export_exact":true,"mlir_exact":true,"status":"checked"}
```

The three `exact` fields are the eager, exported and lowered results. `numerical_contracts` in the same file pins the arithmetic of each mapping, and the generated tests fail when the design has changed. A matched region is only a candidate. A product recognized inside a **convolution** can still leave packing on the host, so check an execution trace before you count device work.

## Pages in reading order

1. [Convolution as a matrix product](convolution-as-a-matrix-product.md)
2. [Generate tests with proofs](generate-tests-with-proofs.md)
3. [Package tests from an application](package-tests-from-an-application.md)
4. [Scope of the generated proofs](scope-of-the-generated-proofs.md)
5. [Equivalence of regions and mappings](equivalence-of-regions-and-mappings.md)
6. [Output rounding order and product grouping](output-rounding-order-and-product-grouping.md)
7. [Find equivalent forms by equality saturation](find-equivalent-forms-by-equality-saturation.md)
8. [Check a rewrite proof with Lean](check-a-rewrite-proof-with-lean.md)

Next: [Convolution as a matrix product](convolution-as-a-matrix-product.md)
