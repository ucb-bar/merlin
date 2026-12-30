# Fusion, dispatch and quantization

Quantization changes the computation that Merlin must preserve. A byte store and a four-bit clamp can produce different answers even when they use the same accumulator.

```text
PyTorch + recipe  →  captured arithmetic  →  legal regions  →  placed calls
       ↑                       ↑                   ↑                 ↓
 calibration samples     scales, rounding    spec bindings     OOT compiler
```

| Question | Inspect |
|---|---|
| Which operations can fuse? | [Discovery](../src/merlin/compiler/discovery/) and [SSA boundaries](../src/merlin/compiler/discovery/space.py) produce `candidates.json`. |
| What did the compiler select? | [Placement](../src/merlin/compiler/placement/) records inputs, outputs and remaining host work in `placement.json`. [Outlining](../src/merlin/compiler/interface/) writes the selected interface. |
| Which grids fit? | `merlin design quant-formats SPEC` shows [operand bounds](../src/merlin/contracts/numerics/formats.py). Check the [recipe](../src/merlin/contracts/numerics/recipes.py) and [readout](../src/merlin/contracts/numerics/readout.py) separately. |
| Which recipe ran? | Match [capture identity](../src/merlin/compiler/quantization/capture.py), workload, phases and recipe digest. Compare [observers](../src/merlin/testgen/quantization/search.py) with identical samples and floating references. |

## Follow one logical grid through PyTorch and placement

Run from the repository root with model2MLIR and TorchAO installed. Use an empty output directory. The calibrated fixture requires ATen's default CPU capability.

```sh
spec=examples/designs/gemmini/spec
merlin design recipe "$spec" --mapping matmul --format W4A4 --calibration-count 8
merlin oot new out/grid-oot --target gemmini --flavor xdsl --levels tile,isa --design "$spec"
ATEN_CPU_CAPABILITY=default merlin design capsules "$spec" \
  --oot out/grid-oot --calibrated-format matmul W4A4
```

The recipe uses INT8 ports. Activations span −8 through 7 with one scale per tensor. Weights span −7 through 7 with 16 channels per scale. For a rounded value of 12, the byte store returns 12 while the four-bit output must be 7. Keep the accumulator exit and the narrower clamp in the captured program. W4A8 can use the byte exit when the exact rounding and saturation agree.

Open `out/grid-oot/tests/capsules/calibration/matmul/profiles/W4A4/`. For a declared application, make weights and calibration data available to `M2M_PYTHON`.

```sh
merlin design capture "$spec" --mapping matmul --workload resnet50 \
  --format W4A4 --observer minmax --m2m-python "$M2M_PYTHON" --out out/resnet-w4a4
```

`--oot PATH` adds backend admission before capture. Each [phase](../src/merlin/compiler/quantization/workload.py) gets prepared MLIR, candidates and a placement report. [Inter-layer proposals](../src/merlin/compiler/quantization/dataflow.py) need calibration and evaluation before selection.

## Use an OOT quantizer for a PyTorch section

The spec defines the arithmetic. Merlin checks the design and recipe against the OOT's [data-only numerical contract](../src/merlin/oot/repository/quantization.py), then computes the section with shared arithmetic. The backend under test cannot provide the reference.

For Atlas, supply float32 `lhs` and `rhs` arrays in logical matrix order in `operands.npz` and an OOT with matching numerical schemes.

```sh
spec=examples/designs/atlas/spec
merlin design recipe "$spec" --mapping mxu1_matmul --oot ../atlas-mlir
merlin design quant-section "$spec" --mapping mxu1_matmul --oot ../atlas-mlir \
  --inputs operands.npz --out out/mxu1-section
```

MXU1 accumulation and scale restoration differ from the raw MXU0 FP8 recipe. Check the selected mapping and recorded recipe before comparing sections. A passing section covers those operands. Measure model accuracy and cycles on the full workload.

[Dispatch choices](dispatch-selection.md) · [Equivalent expressions](equality-saturation.md) · [Numerical capsules](derivation-capsules.md)
