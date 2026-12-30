# Quantization and its effect on fusion

**Quantization** fixes the arithmetic a compiled program must preserve, and with it which operations a dispatch may absorb. After this page you can derive a recipe from a design and explain why a narrower grid blocks a fusion.

## Derive a recipe

A recipe says how weights and activations are rounded and clamped. Merlin derives it from the number formats of the design:

```console
$ merlin design recipe examples/designs/gemmini/spec --mapping matmul --format W4A4 --calibration-count 8
"activation": {"dtype": "int8", "granularity": "tensor", "quant_min": -8, "quant_max": 7, ...},
"weight": {"dtype": "int8", "granularity": "channel", "channels_per_scale": 16,
           "quant_min": -7, "quant_max": 7, ...},
"accumulator_dtype": "int32"
```

For four-bit weights and activations the ports stay INT8 and only the ranges shrink: activations span −8 to 7 with one scale per tensor, weights −7 to 7 with one scale per 16 channels.

## Why the grid decides fusion

A device that stores a scaled result as a byte saturates at the byte range. Take a rounded value of 12. A byte store returns 12, but a four-bit output must be 7. On `W4A4` the captured program therefore applies the narrower clamp itself, and placement cannot absorb the scaling into the dispatch. On `W4A8` the output is a byte again, and a dispatch can use the byte exit. You see the outcome as the `exit` of each alternative in [placement.json](README.md#read-why).

## Capture a workload

`merlin design capture` quantizes a workload the design declares with such a recipe. It needs model2MLIR and TorchAO:

```sh
merlin design capture "$spec" --mapping matmul --workload resnet50 \
  --format W4A4 --observer minmax --m2m-python "$M2M_PYTHON" --out out/resnet-w4a4
```

`merlin design quant-section` computes the reference for one section of a model from the design, so the **compiler under test** never provides its own. Name the mapping you mean, because two mappings of one design can round differently ([example](conversion-of-regions-into-dispatches.md#tiles-with-their-own-arithmetic)). A passing section covers its operands only, so measure accuracy on the full workload. [Notebook 04](../../examples/tutorials/04-fusion-and-dispatches.ipynb) follows a capture through placement.

Next: [Select dispatches](../06-select-dispatches/README.md)
