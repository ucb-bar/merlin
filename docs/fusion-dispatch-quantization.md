# Fusion, dispatch and quantization

The same design can authorize several numerical implementations of a source graph. Merlin first matches the source math to the selected design and its readout bindings. Placement chooses among the legal regions. A frontend quantizer can change the source math, so captures identify its exact recipe and discovery examines the resulting program.

| Question | Implementation | Evidence to inspect |
|---|---|---|
| Which source operations can fuse or share a dispatch? | [Core discovery](../src/merlin/compiler/discovery/__init__.py) matches contractions, readout chains, shared operands and guarded rewrites. [SSA boundary analysis](../src/merlin/compiler/discovery/space.py) is shared by PyTorch operator probes, bundle reports and quantized workload capture. | `candidates.json` describes directly placeable regions, grouping and rewrite opportunities. `placement.json` shows external operands, observable outputs, and host work for an illustrative legal partition. |
| Which choice will the compiled program execute? | [Placement](../src/merlin/compiler/placement/) selects compatible regions. [Global transformations](../lib/transformations/global-opt/) can apply a guarded rewrite before rediscovery. [Interface materialization](../src/merlin/compiler/interface/) outlines selected dispatches. | A lowering run writes the selected interface. With automatic dispatch enabled, inspect the search report and selected plan. The OOT supplies its physical implementation and execution receipt. |
| Which input grids, precision and requantization exits can the mapping express? | [Format inference](../src/merlin/contracts/numerics/formats.py) checks operand and accumulator bounds. [Recipe derivation](../src/merlin/contracts/numerics/recipes.py) constructs the supported static-integer or raw finite-FP8 frontend policy. [Readout semantics](../src/merlin/contracts/numerics/readout.py) define rounding and saturation. | `merlin design quant-formats SPEC` reports grids and adapter limitations. `merlin design recipe` shows a selected recipe. |
| Which policy was applied to this test or model? | [Workload capture](../src/merlin/compiler/quantization/workload.py) and the [observer search](../src/merlin/testgen/quantization/search.py) verify the [same capture identity](../src/merlin/compiler/quantization/capture.py). [Source graph analysis](../src/merlin/compiler/quantization/dataflow.py) identifies possible inter-layer policies before calibration. | The recorded bundle must match the workload, phase roster and selected recipe. Observer comparison uses identical samples and floating reference outputs. Inter-layer proposals require a selected implementation and evaluation. |
| Which encoder does a native backend support? | The [OOT quantization provider](../src/merlin/oot/repository/quantization.py) loads the explicitly selected backend, asks for a recipe, and checks it against the OOT's numerical schemes. The backend supplies encoding and scale selection. | The CLI can inspect the admitted recipe and capture a panel using it. The panel must record that same recipe before Merlin publishes its output. |

## Follow one logical grid through PyTorch and placement

The following commands run from the Merlin checkout in a model2MLIR/TorchAO environment. W4A4 uses signed logical grids on byte operand ports. Gemmini's scaled store saturates to eight bits. A four-bit activation needs the accumulator exit and the narrower clamp in the frontend program. W4A8 can use the bound byte requantization when the captured source matches the device exit.

```sh
spec=examples/designs/gemmini/spec
merlin design recipe "$spec" --mapping matmul --format W4A4 --calibration-count 8
merlin oot new "$TMPDIR/grid-oot" --target gemmini --flavor xdsl --levels tile,isa --design "$spec"
merlin design capsules "$spec" --oot "$TMPDIR/grid-oot" --calibrated-format matmul W4A4
```

The calibrated tests and candidate reports are under `tests/capsules/calibration/matmul/profiles/W4A4/`. For an application declared in `app.py`, select that same grid with `merlin design capture "$spec" --mapping matmul --workload resnet50 --format W4A4 --observer minmax --m2m-python "$M2M_PYTHON" --out "$TMPDIR/resnet-w4a4"`. The model, weights and calibration samples must be available to that interpreter. Supply `--oot PATH` to require the backend to admit the policy before capture. Each captured phase gets prepared MLIR, candidates, and a placement report. The [dispatch guide](dispatch-selection.md) shows how to lower this bundle and compare alternative placements.

## Use an OOT quantizer for a PyTorch section

A backend can supply `global-opt/quantization/capture.py` with three functions. `recipe_for(design, mapping)` returns an admitted policy carrying `design_sha256` and `mapping`. `capture_section(oot, design, mapping, lhs, rhs, directory)` writes the captured section and its `recipe.json`. A backend that can capture a complete reduction can also implement `capture_full_reduction` with the same arguments. The caller supplies logical operands and the backend's Python dependencies.

```sh
spec=examples/designs/atlas/spec
merlin design generate "$spec" --case declared_workload --out "$TMPDIR/atlas-matrix"
merlin design recipe "$spec" --mapping mxu1_matmul --oot ../atlas-mlir
merlin design quant-section "$spec" --mapping mxu1_matmul --oot ../atlas-mlir \
  --inputs "$TMPDIR/atlas-matrix/test.json" --full-reduction --out "$TMPDIR/mxu1-section"
```

The generated matrix supplies the logical input values. The selected backend computes its own model47 golden and verifies it against the pinned exporter. An NPZ with float32 arrays named `lhs` and `rhs` in logical matrix order is also accepted. The live Atlas mixed compiler requests the same OOT policy for device products in a full phase. The provider must publish a numerical scheme matching the selected design revision.

Pass the captured section's `program.mlir` to `merlin design capsules SPEC --oot STARTER --program SECTION/program.mlir` to inspect its dispatches. The supplied program's `candidates.json` lists its bound tiles in source order and any opportunities to retain a weight or a rounded BF16 partial. A partial that another operation also consumes must remain observable. The section and starter must match the selected design revision.

To include the numerical check in a fresh starter, let the capsule generator call the provider. The section stores the full logical operands used for calibration, its program, the admitted recipe and the provider's tensors. Replay repeats the capture and checks every saved tensor bit, including the sign of zero. Inputs larger than a single tile use the provider's complete-reduction entry point. For MXU1 this covers the leading output tile across the full K dimension.

```sh
merlin design capsules "$spec" --oot "$TMPDIR/starter" \
  --provider-section ../atlas-mlir mxu1_matmul "$TMPDIR/atlas-matrix/test.json"
MERLIN_QUANTIZATION_OOT=../atlas-mlir python -m pytest -q "$TMPDIR/starter/tests/capsules" -k provider_section
```

The test uses the numerical provider's Python environment and pinned exporter. Multiple provider roots can be supplied in `MERLIN_QUANTIZATION_OOT` using the platform path separator.

For an aligned parent that spans at least two reduction panels, a mapping that declares positive-zero tail padding also gets a single-tile case and a case one K element short of two tiles. Both use tile-aligned M and N. On stock Atlas MXU1 the second case has K=63, so only the final reduction lane needs padding. This geometry comes from the MLSys corpus generator. [Pinned tail-isolation generator](https://github.com/ucb-bar/merlin/blob/e7df771e8d21a51d4a21a6eeaa50c1baa17a0006/src/merlin/targetgen/corpus_synth.py)

The [equality-saturation experiments](equality-saturation.md) and [capsule suite](derivation-capsules.md) replay supported identities and numerical boundaries. Running one capsule establishes evidence for its inputs and arithmetic. End-to-end model accuracy and performance require workload runs.
