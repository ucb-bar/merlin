# Stores and configuration commands

This page says how Merlin counts the bytes of a Gemmini store and which state a configuration command selects.

## Stores

The shared [row effect builder](../../../src/merlin/contracts/isa/row_effects.py) reads the store cases, the register widths and the readout flags of the design. It rejects layouts that disagree with each other.

| Store | Bytes written |
|---|---|
| Plain, full width | Complete blocks of 16 columns and a last block of 1 to 16 columns. A 16-column block of accumulator elements writes 64 bytes per row |
| Scaled | 16 bytes per row for the same 16 columns |
| Pooled | One window rule of its own. A sample outside the image contributes zero |

A signed max pool that needs a minimum at the border must still write that border. Merlin declines a window with no image sample. Check the border cases:

```sh
python -m pytest tests/unit/verification/test_pool_store.py
```

A store that has retired still needs the synchronization rule of the platform before the host can read its output.

## Configuration commands

`Config.load` assigns bits 4 through 3 to `state` and caps the value at 2. `@configure(config.load, bank="state")` selects the context whose stride the next move reads. The transfer mapping checks that both the load form and the store form declare `host_stride_bytes`.

## Rolling transfers

The shared [rolling verifier](../../../src/merlin/verification/rolling.py) reads the row-transfer fields from [sw.py](spec/sw.py). It checks a declared rolling schedule against the commands a program issued. It covers raw i32 readout and biased i8 readout at unit scale.

## Look at the generated records

Scheduling and CCA read the same controller rules. Merlin derives load addresses, strides and transfer widths from the ISA. To see the expanded rules, or to use them outside this checkout, export the design as data:

```sh
merlin design export examples/designs/gemmini/spec --out out/scratch/gemmini-spec
merlin design inspect out/scratch/gemmini-spec --facts out/tools/circt/gemmini
```

The export writes `command-binding.json` beside the other files. Edit the source rules and export again when the hardware changes.
