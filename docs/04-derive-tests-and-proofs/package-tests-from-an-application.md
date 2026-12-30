# Package tests from an application

A test that comes from a real model exercises the shapes and values a compiler meets in practice. After this page you can cut such tests out of a captured application, each with an **expected result** that was computed on the CPU.

All commands on this page run in the environment that has PyTorch and model2MLIR installed.

## The sections of one phase

```sh
python -m merlin.testgen.workload.section_replay phase "$BUNDLE" \
  --design examples/designs/gemmini/spec --program "$PHASE" --out "$DIR"
```

The command replays every section of the phase at the values that flow through the running model. It checks the section graph in PyTorch and the connected interfaces after lowering, and writes `interface-replay.json`. It fails when the connected replay does not match.

## One application for several designs

The CPU results of the sections do not depend on the design. Build them once and lower them per design:

```sh
python -m merlin.testgen.workload.applications "$BUNDLE" \
  --target "$SPEC_A" "$OUT_A" --target "$SPEC_B" "$OUT_B"
```

The bundle must hold the saved PyTorch exports, so capture it with the `--keep-exports` option of `m2m`, or pass an export you have with `--export PROGRAM FILE`. Add `--element bf16` when the capture declares BF16. Each output directory receives the verified PyTorch results, the lowering for its design and an index of the section signatures. [applications.py](../../src/merlin/testgen/workload/applications.py) offers the same from Python, for a PyTorch module in memory.

## One product inside a phase

When a test should start at a single product, select it in the saved phase by its qualified name, its region or its operation index:

```python
from merlin.testgen.workload.contraction_tiles import captured_contraction, capture_contraction_case

product = captured_contraction(bundle, "prefill", fqn="lm.model.layers.0.self_attn.q_proj")
```

Then choose the source intervals of a tile and call `capture_contraction_case` with two functions of your own: an encoder that turns a logical panel into the two operands the device takes, and a reference that computes the expected result on the CPU from those operands. Panels whose second operand is identical byte for byte share one argument in the exported program. Merlin checks the encoded bytes before it binds them. [Notebook 02b](../../examples/tutorials/02b-dispatch-and-native-validation.ipynb#2-application-derived-tiles) walks through this for a product of Atlas.

## Your own cases

[package_cases](../../src/merlin/testgen/workload/pytorch_corpus.py) saves cases you built yourself. A case is a name, an export directory, concrete inputs and expected arrays that were computed independently. The function stores the PyTorch case, the checked CPU result and the placed program together. [Notebook 02](../../examples/tutorials/02-experiment-prep.ipynb) shows how to supply cases.

Next: [Scope of the generated proofs](scope-of-the-generated-proofs.md)
