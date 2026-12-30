# Gemmini

The [design](spec/) declares 27 RoCC instructions, their [bit layouts](spec/isa_encoding.py), signed int8 **matrix products** with int32 accumulation, and which instructions a compiler can emit.

```sh
SPEC=examples/designs/gemmini/spec
merlin design lint "$SPEC"
merlin design inspect "$SPEC"
merlin design generate "$SPEC" --case three_panels --out out/scratch/gemmini-three-panels
merlin oot new out/scratch/gemmini-compiler --target gemmini --flavor xdsl \
  --levels auto --design "$SPEC" --input merlin.placed
```

`generate` multiplies a 16×48 matrix by a 48×16 matrix with fixed inputs and writes standard MLIR, the operands and the exact outputs. `oot new` writes the starting point of a compiler: the virtual tile and ISA dialects and their tests. Running on the device needs a finished compiler.

## The six files

Follow one value across the files. The 16-lane mesh reads a row of 16 signed bytes. The same row of 32-bit accumulator elements needs 64 bytes.

| File | What to review | What Merlin derives or checks |
|---|---|---|
| [config.py](spec/config.py) | `GemminiConfig`, queues, DMA and RTL ports | Row counts, bank depths, address widths and the configuration digest |
| [nums.py](spec/nums.py) | Signed port widths, `@equation` arithmetic and readout modes | Executable scalar functions and the exported reduction contract |
| [isa_encoding.py](spec/isa_encoding.py) | `GemminiEncoding` selects the fields of each register | Layouts for the selected geometry. `bits(name, high, low)` includes both ends |
| [isa.py](spec/isa.py) | [Commands](../../../docs/01-describe-a-design/declare-instructions.md) and [sequencers](../../../docs/01-describe-a-design/declare-a-sequencer.md) in decode order | Instruction records and their binding to the RTL command stream |
| [sw.py](spec/sw.py) | `GemminiSoftware` declares storage, compute, transfers and the interface | Each bound field must exist on its instruction form |
| [app.py](spec/app.py) | `application()` groups each model's phases, repeated calls, calibration and metrics | Dependencies and output indices must refer to declared phases |

After an edit, run `merlin design lint`, `merlin design inspect` and `python -m pytest tests/unit/contracts/test_authoring.py`. The [contracts page](../../../src/merlin/contracts/README.md) walks through the declaration of `MVOUT`.

## Which instructions a compiler emits

The matrix and convolution sequencers in [isa.py](spec/isa.py) tag 15 entries, setup commands included. A [study](../../experiments/README.md#hardware-control) with `compiler.hardware_control: forbidden` requires the compiler to issue primitive commands instead. The **hardware description** stays the same under either policy. CCA still recognizes the opcodes of the hardware loops and stops inferring effects at a controller it cannot follow.

## Evaluation inputs of the models

`app.py` pins the list of evaluation samples by SHA-256. An evaluation record gives the location of that list in `evaluation_manifest.path`, relative to the record, and Merlin checks the declared hash against the bytes of the file. The list names samples and their expected hashes. Evaluating a model also needs the inputs, the weights and the recorded outputs. The matrix probes need no dataset.

## Simulators

Run `merlin oot sims --target gemmini --check` to see available builds and compare
them with the pins in [sims/](sims/). Merlin picks the first available build
at the requested fidelity. Spike checks instruction results, annotated Spike
estimates cycles, and gsim and Verilator run elaborated RTL. Set the host paths
in [the environment template](.env.example). See the [source revisions](provenance/sources.json)
and [how to compare a kernel with expert code](../../../docs/09-common-compute-abstraction/compare-a-binary-with-expert-code.md).

Apply [`libgemmini-rounding.patch`](sims/libgemmini-rounding.patch) in spike-timing's `examples/gemmini` before you run `build.py`. Without it, Spike rounds a scaled result just below a whole number up to the next one, for example 109 times 1/109 to 2, and calls a correct compiler wrong. The RTL returns 1. The digests in `functional.json` and `cycle-approx.json` are of builds without the patch, so repin after the build or pass `--unpinned`.
