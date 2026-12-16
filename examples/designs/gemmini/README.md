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

To inspect an expert, prepare the pinned Exo cross-build bundle, including its original MIT notice, with the following command. Pass the directory containing `public-reference` and `licenses` as `EXO_BUNDLE`.

```sh
python examples/designs/gemmini/provenance/prepare_cca_experts.py \
  --bundle "$EXO_BUNDLE" --facts out/tools/circt/gemmini --out out/experts/gemmini/exo
merlin cca analyze "$CANDIDATE_LIFT" --expert out/experts/gemmini/exo/lifts/matmul \
  --out out/experts/gemmini/comparison
```

Both lifts must name the corresponding buffer ranges for a paired optimization proposal. The preparation index records each expert's arithmetic and ABI scope. The two Exo variants use scaled INT8 output, and the convolution uses valid padding. Their lift evidence records a path through the declared entry. Numerical equivalence, emitted schedules, and speed still need execution evidence. The `sources/` directory can be granted separately from `lifts/` for matched agentic studies. [Source and binary pins](provenance/exo-experts.json)

The experiment can bind `--expert-catalog out/experts/gemmini/exo/experts.json` and let the agent select `--expert-id matmul` or `--expert-id convolution`. The catalog resolves only its own relative paths and verifies the analysis and original program digests before using its records.

Run `trace_cca_expert.py --help` for the functional oracle. It verifies the hash of the upstream ELF and compiled archive, runs the original numerical harness, and verifies the trace of the same archive in a smaller ABI harness. The trace records functional execution, while performance uses the separately qualified cycle model. [Expert oracle reproducer](provenance/trace_cca_expert.py)

[Simulator configuration](sims/) · [Compiler study](experiments/) · [Source provenance](provenance/)
