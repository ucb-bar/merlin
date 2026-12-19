# Atlas compiler experiment pilot

The pilot builds an OOT xDSL compiler from the Atlas ISA and typed mappings. The
author sees the generated dialect and writes conversions and scheduling passes.
The grader compiles checked MLIR tile calls, validates the image
and ABI, then runs Penguin in strict mode. The entire output window, original
inputs and memory guards must match the independent host result before cycles
count. The final panel runs on separate PyTorch captures.

The author can inspect the untuned development dispatch catalog and its legal
residency edges, and query the CIRCT facts for the selected Atlas elaboration.

| File | Purpose |
| --- | --- |
| [study-pilot.json](study-pilot.json) | Captures, evaluator inputs and one EL2 pilot |
| [run-pilot.json](run-pilot.json) | Fresh authoring workspace, functional gate, parallel optimization arms and final gate |
| [task.md](task.md) | Compiler task visible to the author |

Use `merlin oot prepare-image-panel` to bind each interface to its original
PyTorch capture and a Penguin binary. Build Penguin from
[`2bfb6b41`](https://github.com/ucb-ee194-tapeout/penguin-perfmodel/tree/2bfb6b41e91940bfbea4ce596a665b2ccf669636)
with `NPU_CONFIG=atlas` and `--features rtl-numerics`. The Atlas backend's
`tools/check_penguin_image.py` runs the baseline using the complete
`--atlas-compile` pipeline from
[`8ee175c8`](https://github.com/ucb-bar/atlas-mlir/tree/8ee175c8614b517f80048886685a3e4029b98520).
Both compilers use the same captured tensors, precision, hardware model and ABI.
The resulting speedup covers the device image.

For a direct check, run the grading command from the Merlin checkout.
The checker and its Python dependencies belong to the evaluator snapshot,
separate from the compiler being graded.

```sh
merlin oot grade-images "$ATLAS_OOT" --design examples/designs/atlas/spec \
  --panel "$MERLIN_IMAGE_PANEL" --checker "$MERLIN_IMAGE_CHECKER" \
  --runner "$MERLIN_IMAGE_RUNNER" --out out/atlas-image-grade --verdict
```

Set the named paths in the study through the environment or
`merlin agent prepare study-pilot.json --input NAME=PATH --out DIR`. Review
`doctor.log` and `prep.json`, then use
`merlin agent study study-pilot.json --prepared-inputs DIR/prep.json --plan` to
check the launch configuration without starting it.

The full study needs connected MXU/VPU programs, complete application phases,
and an equivalent handwritten comparison that measures host and launch work too.
