# Atlas

The [authored ISA](spec/isa.py) and [encoding declarations](spec/isa_encoding.py) describe the instruction words. Merlin reads the portable compiler views in `spec/public/`, including the scalar, DMA, vector and matrix instructions for the selected design.

The virtual tile dialect models MXU0's ordered FP8-to-BF16 multiply-add and MXU1's anchored reduction. Their numerical contracts specify where rounding happens and when a continuation consumes a BF16 partial. The machine dialect describes encoded instructions and operand constraints. A backend supplies tile allocation, scheduling and executable code generation.

## Generate and verify the dialects

From the Merlin checkout:

```sh
SPEC=examples/designs/atlas/spec
OOT=out/scratch/atlas-compiler

merlin design inspect "$SPEC"
merlin oot new "$OOT" --target atlas --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed
python -m pytest "$OOT/tests/machine" "$OOT/tests/tile"
```

With LLVM/MLIR installed, build the native verifiers from the generated ISA CMake project. `machine-opt --encode` checks an ordered stream; `--encode-words` encodes independent instructions. The [native dispatch notebook](../../tutorials/02b-dispatch-and-native-validation.ipynb) checks a complete K64 MXU1 reduction on a ResNet-50 tile and compares reloading and retaining the rounded partial.

## Extract RTL facts and lift kernels

```sh
merlin circt extract --design examples/designs/atlas --fir "$ATLAS_FIR" \
  --source-root "$ATLAS_SOURCE_ROOT" --out out/tools/circt/atlas
merlin cca lift --words "$ATLAS_WORDS" --target examples/designs/atlas/cca.json \
  --facts out/tools/circt/atlas --out out/tools/cca/atlas
merlin cca show out/tools/cca/atlas
merlin cca analyze out/tools/cca/atlas --out out/tools/cca/atlas
```

CIRCT extraction identifies decoder masks, operand fields, memories and compute geometry. CCA follows scalar control flow, including the branch delay slot, and uses the ISA and RTL facts to decode commands and operand indices. A device write may make later scalar values unknown. The [CCA notebook](../../tutorials/07-cca.ipynb) assembles and lifts pinned upstream kernels and shows where each run stops.

For aligned DMA and vector moves, the analysis reports exact VMEM and matrix-register row ranges. A DMA command reaches a consumer only after the wait for its channel. The modeled MXU commands expose their matrix-register operands while marking weight and accumulator slots unresolved, so the analysis stops any retention claim at those instructions. [Atlas effect bindings and RTL provenance](cca.json)

[Simulator configuration](sims/) · [Source provenance](provenance/)
