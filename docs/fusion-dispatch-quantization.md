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

## Generate a TorchAO hook before capture

`merlin oot new --design` writes `frontend/torchao_quantizer.py` for designs with admitted numerical recipes. The hook reads the portable snapshot in `frontend/spec/`, verifies its design digest and checks the selected device policy against `global-opt/quantization/schemes.json`. Edit the authored design and regenerate the OOT to change the contract.

Run this example from the Merlin checkout with PyTorch, TorchAO, `ml_dtypes` and the pinned model2MLIR on the Python path.

```sh
work=$(mktemp -d)
python -m merlin.cli oot new "$work/oot" --target atlas --flavor xdsl \
  --levels tile,isa --input merlin_iface --output encoded_isa --design examples/designs/atlas/spec
python tests/integration/contracts/check_torchao.py "$work/oot" mxu0_matmul "$work/mxu0"
python tests/integration/contracts/check_torchao.py "$work/oot" mxu1_matmul "$work/mxu1"
```

The [example](../tests/integration/contracts/check_torchao.py) loads the hook with `runpy.run_path`. It calls `profile(mapping)` to inspect the recipe, then passes `quantizer(mapping)` to model2MLIR's `rewrite` on an exported PyTorch matmul. Inspect `annotations.json`, `deployed.pt2`, `bundle/recipe.json` and `interface/dispatch-selection.md` under `$work/mxu0`. The check replays the selected virtual plan and compares BF16 words in PyTorch, captured MLIR and Merlin's interface against an independent reference. It stops before device code generation.

- **MXU0** accepts a pair of finite CPU FP32 operands for one logical output tile. It transposes the weight as declared, casts at unit scale to E4M3 and rounds each ordered accumulation step to BF16.
- **MXU1** takes `calibration_inputs=(lhs, rhs)` for one logical reduction. The example checks two K panels and reuse of the rounded BF16 partial. The source `recipe` records scaling. The generated backend admits the raw `tile_recipe` after scaling and packing. The frontend restores the scale once after the last panel.
- **Gemmini** uses the same hook with `quantizer("matmul", model=model, calibration_count=4, quant_format="W4A4")`. model2MLIR builds the PT2E quantizer for the layers covered by that recipe.

### Calibrate an exported model

The Atlas [numerical spec](../examples/designs/atlas/spec/nums.py) declares scale rules and allowed weight optimizers. Use the generated hook from the example above. A calibration sample is a tuple of positional CPU tensors.

```sh
python - "$work/oot" <<'PY'
import runpy
import sys
from pathlib import Path

import torch
from m2m.quantize.authored import rewrite

hook = runpy.run_path(str(Path(sys.argv[1]) / "frontend/torchao_quantizer.py"))
model = torch.nn.Sequential(torch.nn.Linear(33, 34), torch.nn.Linear(34, 16)).eval()
x = torch.randn(2, 33)
source = torch.export.export(model, (x,))
quantizer = hook["quantizer"]("mxu1_matmul", recipe="tile_static",
                             calibration_samples=[(x,)], weight_optimizer="awq_gptq")
graph, sites = rewrite(source, quantizer)
assert all(site["status"] == "replaced" for site in sites)
program = torch.export.export(graph, (x,))
print(program.module()(x).shape, sites[1]["weight_exponents"])
PY
```

| Recipe | Linear activation | Weight | Q, K, V within each head | Probability |
| --- | --- | --- | --- | --- |
| `tensor` (default) | Calibrated per site | One tensor | Live reference | Live reference |
| `tile_static` | Calibrated per site | Output panel | Live reference | Fixed exponent −8 |
| `tile_dynamic` | Live row block | Output panel | Live never-clip | Live never-clip |

The reference exponent is the BF16 peak's binary exponent minus eight. All-zero groups use zero. The never-clip rule increases the exponent by one if the resulting magnitude would exceed 448. Panel weights and live linear row blocks use never-clip. Their widths come from the mapping's N and M dimensions respectively. Each exponent covers the full K dimension, including a padded final instruction.

Choose `none` (default), `awq`, `gptq` or `awq_gptq`. For the bring-up recipes `atlas_v1_awq_tile_static` and `atlas_v1_awq_tile`, pair `awq_gptq` with `tile_static` and `tile_dynamic` respectively. Without optimization, `tile_dynamic` can take `calibration_samples=[]`. The graph computes live scales on every invocation. Static linear calibration and weight optimization require samples.

AWQ rescales compatible producers and every linear reader together. It leaves unsupported edges unchanged. GPTQ compensates rounding errors on the pinned weight grid. Optimization refuses shared linear weights. Site reports record the selected scales, calibration and weight hashes and any applied fold. Check refusals when integrating a model. This frontend covers stored linear weights and recognized softmax attention pairs. The isolated matrix probe uses the operand-pair API and has no upstream parameters to optimize.

## Use an OOT quantizer for a PyTorch section

A backend can supply `global-opt/quantization/capture.py` with three functions. `recipe_for(design, mapping)` returns an admitted policy carrying `design_sha256` and `mapping`. `capture_section(oot, design, mapping, lhs, rhs, directory)` writes the captured section and its `recipe.json`. A backend that can capture a complete reduction can also implement `capture_full_reduction` with the same arguments. The caller supplies logical operands and the backend's Python dependencies.

```sh
spec=examples/designs/atlas/spec
merlin design recipe "$spec" --mapping mxu1_matmul --oot ../atlas-mlir
merlin design quant-section "$spec" --mapping mxu1_matmul --oot ../atlas-mlir \
  --inputs operands.npz --out "$TMPDIR/mxu1-section"
```

For this example `operands.npz` holds float32 arrays named `lhs` and `rhs` in logical matrix order. The live Atlas mixed compiler requests this same OOT policy for device products in a full phase. The backend owns the model47 accumulation, scale restoration and pinned exporter. The generated starter also exercises a distinct raw FP8 recipe on MXU0. Select the mapping and OOT explicitly to reproduce the intended arithmetic.

The [equality-saturation experiments](equality-saturation.md) and [capsule suite](derivation-capsules.md) replay supported identities and numerical boundaries. Running one capsule establishes evidence for its inputs and arithmetic. End-to-end model accuracy and performance require workload runs.
