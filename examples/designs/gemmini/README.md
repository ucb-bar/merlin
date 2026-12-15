# Gemmini

The standalone [design spec](spec/) declares 27 RoCC instructions, their [bit layouts](spec/isa_encoding.py), signed int8 matrix products with int32 accumulation, and compiler policy. The study compiler emits primitive instructions. CCA can also decode and lift the hardware loop instructions.

```sh
SPEC=examples/designs/gemmini/spec
merlin design inspect "$SPEC"
merlin design generate "$SPEC" --case three_panels --out out/scratch/gemmini-three-panels
merlin oot new out/scratch/gemmini-compiler --target gemmini --flavor xdsl \
  --levels auto --design "$SPEC" --input merlin.placed
```

The reference case multiplies a 16×48 matrix by a 48×16 matrix with deterministic inputs. The generator writes standard MLIR, operands and exact outputs. The OOT generator writes the virtual tile and ISA definitions and their tests. Device execution requires a completed backend.

## Extract RTL facts

Point `GEMMINI_FIR` to elaborated FIRRTL and `CHIPYARD` to the corresponding source checkout. The [CIRCT configuration](circt.json) identifies the design top and decoder inputs.

```sh
merlin circt extract --design examples/designs/gemmini --fir "$GEMMINI_FIR" \
  --source-root "$CHIPYARD" --out out/tools/circt/gemmini
merlin circt show out/tools/circt/gemmini --kind command
```

The facts include decoded commands, bit slices, memory banks and compute geometry, with references to the supporting CIRCT operations and source locations. [RTL and numerical walkthrough](../../tutorials/02a-rtl-and-numerical-validation.ipynb)

## Lift a kernel

```sh
merlin cca lift --elf "$ELF" --target examples/designs/gemmini/cca.json \
  --facts out/tools/circt/gemmini --out out/tools/cca/gemmini
merlin cca show out/tools/cca/gemmini
```

CCA follows scalar execution and recovers accelerator commands, operands, dataflow and loops. Accelerator responses and writes may make later scalar values unknown. A comparison against a simulator trace reports how far the lift agrees with execution. [CCA walkthrough](../../tutorials/07-cca.ipynb)

[Simulator configuration](sims/) · [Compiler study](experiments/) · [Source provenance](provenance/)
