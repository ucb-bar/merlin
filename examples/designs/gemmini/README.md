# Gemmini

The standalone [design spec](spec/) declares 27 RoCC instructions, their [bit layouts](spec/isa_encoding.py), signed int8 matrix products with int32 accumulation, and compiler policy. The study compiler emits primitive instructions. CCA recognizes the hardware loop opcodes and stops inferring effects at unsupported controllers.

```sh
SPEC=examples/designs/gemmini/spec
merlin design lint "$SPEC"
merlin design inspect "$SPEC"
merlin design generate "$SPEC" --case three_panels --out out/scratch/gemmini-three-panels
merlin oot new out/scratch/gemmini-compiler --target gemmini --flavor xdsl \
  --levels auto --design "$SPEC" --input merlin.placed
```

The reference case multiplies a 16×48 matrix by a 48×16 matrix with deterministic inputs. The generator writes standard MLIR, operands and exact outputs. The OOT generator writes the virtual tile and ISA definitions and their tests. Device execution requires a completed backend.

## Reading and changing the spec

Follow a value across six files. For example, the 16-lane mesh reads a row of
16 signed bytes. The same row of 32-bit accumulator elements needs 64 bytes.

| File | What to review | What Merlin derives or checks |
|---|---|---|
| [config.py](spec/config.py) | `GemminiConfig`, queues, DMA and RTL ports | Row counts, bank depths, address widths and configuration digest |
| [nums.py](spec/nums.py) | Signed port widths, `@equation` arithmetic and readout modes | Executable scalar functions and the exported reduction contract |
| [isa_encoding.py](spec/isa_encoding.py) | `GemminiEncoding` selects the fields of each register | Layouts for the selected geometry. `bits(name, high, low)` includes both ends |
| [isa.py](spec/isa.py) | `GemminiISA` lists families in decode order. Decorated functions describe effects and preconditions | Instruction records and constrained bindings to the RTL command stream |
| [sw.py](spec/sw.py) | `GemminiSoftware.target()` binds memory and products. `traffic()` derives transfer effects | Each bound field must exist on its instruction form |
| [app.py](spec/app.py) | `application()` groups each model's phases, repeated calls, calibration and metrics | Dependencies and observable output indices must refer to declared phases |

### Evaluation inputs

The model workloads pin a roster by SHA-256. The evaluation record supplies its
location in `evaluation_manifest.path`, relative to that record. Merlin verifies
both the declared hash and the file bytes. The matrix probes need no dataset.

The [source record](provenance/sources.json) lists paths at a historical Git
revision. To inspect the roster in a checkout with that history, run

```sh
git show e7df771e8d21a51d4a21a6eeaa50c1baa17a0006:examples/gemmini/numerics/MANIFEST.json | sha256sum
```

The historical selection YAML has a different digest from the one recorded in
the roster. Use it only for context. The roster identifies samples and expected
hashes. Evaluating the models also requires the corresponding inputs, weights
and recorded outputs.

### Trace one instruction

The encoding gives `MVOUT` function code 3. Its first source register
holds a host address. The second holds a local address and a tile shape.

```python
MVOUT = Command(3, rs1=host, rs2=prefixed("source", move))
```

The catalog refers to that same declaration by name. The assignment calls
the local read and host write rules, including any scale or pooling.

```python
@command(tiles.MVOUT)
def mvout(host: Host[last.store], source: Local):
    host[:] = source
```

The shared [row effect builder](../../../src/merlin/contracts/isa/row_effects.py)
reads the store cases, register widths and software readout flags. It rejects
inconsistent layouts. For a plain store, it counts complete mesh-width blocks and a
final block of 1 to 16 columns. A 16-column full-width store writes 64 bytes
per row. The corresponding scaled store writes 16 bytes. A pooled store
uses a separate window rule. Samples outside the image contribute zero. A signed
max pool that needs a minimum border must still materialize it. Merlin declines
windows with no image samples. Check the border cases with
`python -m pytest tests/unit/verification/test_pool_store.py`.

For configuration commands, `Config.load` assigns bits 4 through 3 to `state` and caps its value at 2.
`@configure(config.load, bank="state")` selects the context whose stride
the next move reads. The transfer mapping checks that both the load and
store forms declare `host_stride_bytes`. A retired store still needs a
platform synchronization rule before the host can read its output.

`merlin design lint` checks the source structure without importing the package.
`merlin design inspect` validates the assembled design. After editing the
declarations, run `python -m pytest tests/unit/contracts/test_authoring.py`.
Use `export` below to inspect the generated records.

## Command policy

The matrix and convolution sequencers in [isa.py](spec/isa.py) tag 15 entries including setup commands.
[Studies](../../experiments/) with `compiler.hardware_control: forbidden` require compiler-issued primitive commands.
The hardware description stays the same when the policy changes.

Scheduling and CCA use the same [controller rules](spec/isa.py).
Merlin derives load addresses, strides and transfer widths from the ISA.
[RTL sources and assumptions](controller-effects.md)

Pass the spec directory to either tool. To inspect the expanded rules or use
them outside this checkout, export a data-only snapshot.

```sh
merlin design export examples/designs/gemmini/spec --out out/scratch/gemmini-spec
merlin design inspect out/scratch/gemmini-spec --facts out/tools/circt/gemmini
```

The export writes `command-binding.json` beside the generated design views.
Edit the source rules and regenerate this file when the hardware changes.

## Extract RTL facts

Point `GEMMINI_FIR` to elaborated FIRRTL and `CHIPYARD` to the corresponding source checkout. The [CIRCT configuration](spec/config.py) identifies the design top and decoder inputs.

```sh
merlin circt extract --design examples/designs/gemmini --fir "$GEMMINI_FIR" \
  --source-root "$CHIPYARD" --out out/tools/circt/gemmini
merlin circt show out/tools/circt/gemmini --kind command
```

The facts include decoded commands, bit slices, memory banks and compute geometry, with references to the supporting CIRCT operations and source locations. [RTL and numerical walkthrough](../../tutorials/02a-rtl-and-numerical-validation.ipynb)

## Lift a kernel

```sh
merlin cca lift --elf "$ELF" --target examples/designs/gemmini/spec \
  --facts out/tools/circt/gemmini --out out/tools/cca/gemmini
merlin cca show out/tools/cca/gemmini
```

CCA follows scalar execution and recovers accelerator commands, operands, dataflow and loops. Accelerator responses and writes may make later scalar values unknown. A comparison against a simulator trace reports how far the lift agrees with execution. [CCA walkthrough](../../tutorials/07-cca.ipynb)

## Expert collections

[Exo](kernels/exo.json) pins a public source revision, license and cross-built programs. [Agent-generated kernels](kernels/agentic.json) pin local evaluation binaries and their extraction evidence. Keep those binaries in a local bundle.

```sh
merlin cca experts examples/designs/gemmini/kernels/exo.json \
  --bundle "$BUNDLE" --facts out/tools/circt/gemmini --out out/experts/exo
```

The agent-generated collection is local only. If your paths differ, pass `--locations locations.json`
with a local mapping such as `{"bundle": "private-inputs", "files": {"convolution/comparison.elf": "run/forward.elf"}}`.
Paths are relative to the mapping file and its bundle. The manifest still pins every input by digest.
Use `--verify-only` to check the files. Only complete lifts with no unresolved effects enter `experts.json`.

The shared [rolling verifier](../../../src/merlin/verification/rolling.py) reads row-transfer fields
from [sw.py](spec/sw.py). It checks the declared rolling schedule against actual commands.
It covers raw i32 and unit-scale biased i8 readout.

[Benchmark inputs](provenance/benchmark-inputs.json) pin sources and settings.
[Study design](provenance/study-design.json) records historical conditions without reference kernels.
The current EL4 study grants CCA access to a verified expert catalog.

[Simulator configuration](sims/) · [Experiments](../../experiments/) · [Source provenance](provenance/)
