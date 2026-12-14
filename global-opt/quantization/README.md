# Quantization

Merlin derives [the admissible numerical contracts](schemes.json) from operand formats,
reduction order, tile mappings, readout bindings and workload quantization policies.
Each entry pins the numerical recipe as a whole, including the pairing of ranges and
the order of rounding and saturation. Positive calibration sample counts may vary.

When a bundle contains a recipe, Merlin compares it with these contracts before
handing the recipe to the OOT compiler. Admission checks input compatibility.
The compiler must also implement the corresponding lowering. Run `merlin design
capsules SPEC --oot .` to produce TorchAO and numerical witnesses for supported mappings.
