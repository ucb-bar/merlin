# RTL facts and kernel lifting

Set `ATLAS_FIR` to the elaborated FIRRTL, `ATLAS_SOURCE_ROOT` to the checkout it came from and `ATLAS_WORDS` to a file of instruction words.

```sh
merlin circt extract --design examples/designs/atlas --fir "$ATLAS_FIR" \
  --source-root "$ATLAS_SOURCE_ROOT" --out out/tools/circt/atlas
merlin cca lift --words "$ATLAS_WORDS" --target examples/designs/atlas/spec \
  --facts out/tools/circt/atlas --out out/tools/cca/atlas
merlin cca show out/tools/cca/atlas
merlin cca analyze out/tools/cca/atlas --out out/tools/cca/atlas
```

`circt extract` finds decoder masks, operand fields, memories and compute geometry. `cca lift` follows the scalar control flow, the branch delay slot included, and decodes commands and operand indices. A device write can make a later scalar value unknown.

For aligned DMA and vector moves the analysis reports exact row ranges of VMEM and of the matrix registers. A DMA command reaches a consumer only after the wait for its channel. Read `register_dependencies` for the resolved groups and the slots that stay opaque. A register that scalar code can write needs evidence from the complete physical stream.

## Kernels

[kernels/baremetal.json](kernels/baremetal.json) pins the assembly programs of [atlas-npu](https://github.com/ucb-bar/atlas-npu) and their assembler. Set `MERLIN_CCA_ATLAS_NPU` to a checkout of it for the [CCA notebook](../../tutorials/07-cca.ipynb). [The design boundary](../../../docs/09-common-compute-abstraction/README.md#the-design-boundary) gives the command that checks a checkout against the pins.
