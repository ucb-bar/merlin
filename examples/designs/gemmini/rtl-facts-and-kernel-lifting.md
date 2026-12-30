# RTL facts and kernel lifting

## Extract RTL facts

Set `GEMMINI_FIR` to the elaborated FIRRTL and `CHIPYARD` to the source checkout it came from. The [CIRCT declaration](spec/config.py) names the top module and the decoder inputs.

```sh
merlin circt extract --design examples/designs/gemmini --fir "$GEMMINI_FIR" \
  --source-root "$CHIPYARD" --out out/tools/circt/gemmini
merlin circt show out/tools/circt/gemmini --kind command
```

The facts list decoded commands, bit slices, memory banks and compute geometry. Each one refers to the CIRCT operations and source lines that support it. The [RTL and numerical validation notebook](../../tutorials/02a-rtl-and-numerical-validation.ipynb) compares them with the design.

## Lift a kernel

```sh
merlin cca lift --elf "$ELF" --target examples/designs/gemmini/spec \
  --facts out/tools/circt/gemmini --out out/tools/cca/gemmini
merlin cca show out/tools/cca/gemmini
```

CCA follows the scalar execution of a compiled program and recovers the accelerator commands, their operands, the dataflow and the loops. A response or a write of the accelerator can make a later scalar value unknown. A comparison with a simulator trace reports how far the lift agrees with execution. The [CCA notebook](../../tutorials/07-cca.ipynb) does both on two Gemmini programs.
