# Atlas

Merlin reads the compiler views in `spec/` directly. [isa.py](spec/isa.py) describes the scalar, DMA, vector and matrix instruction words of the selected design.

The virtual tile dialect models MXU0's ordered FP8-to-BF16 multiply-add and MXU1's anchored reduction. Their numerical contracts specify where rounding happens and when a continuation consumes a BF16 partial. The machine dialect describes encoded instructions and operand constraints. A backend supplies tile allocation, scheduling and executable code generation.

Both matrix mappings accept a third operand with the previous K32 tile's BF16 result. MXU0 rounds after each product addition. A zero product preserves the partial, including negative zero, while exact cancellation produces positive zero (atlas-torchao `eea3fae`, `src/mxu/accum_torch.py`, `sa_prod_add_bf16`). Run `python -m pytest tests/unit/contracts/test_atlas_stages.py` from the Merlin checkout for a seeded example and a replay of the stored K256 chain.

[`AtlasSoftware.target()`](spec/sw.py) binds the arrays to their shared register interface.
The `.feeds()` declaration permits either array to feed the vector unit. The compiler
chooses which operations to group. `traffic()` checks the engine selectors and slot
accesses against the selected ISA and derives the register and DMA effects.

## Fields for the backend

Merlin keeps three fields of `SOFTWARE.programming` for the backend and reads none of them itself. `image_capacity` gives the bytes of an argument slot, the instruction memory, the stack frame, and its guard, from which a backend decides which calls fit in one program. `separate_port_types` lists the element types whose lanes need a program of their own, and `scaled_pack_headroom` is the exponent of the largest E4M3 binade, which the record of `peak_exponent` subtracts for a pack with a run-time scale.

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
merlin cca lift --words "$ATLAS_WORDS" --target examples/designs/atlas/spec \
  --facts out/tools/circt/atlas --out out/tools/cca/atlas
merlin cca show out/tools/cca/atlas
merlin cca analyze out/tools/cca/atlas --out out/tools/cca/atlas
```

CIRCT extraction identifies decoder masks, operand fields, memories and compute geometry. CCA follows scalar control flow, including the branch delay slot, and uses the ISA and RTL facts to decode commands and operand indices. A device write may make later scalar values unknown. The [CCA notebook](../../tutorials/07-cca.ipynb) assembles and lifts pinned upstream kernels and shows where each run stops.

For aligned DMA and vector moves, the analysis reports exact VMEM and matrix-register row ranges. A DMA command reaches a consumer only after the wait for its channel. Inspect `register_dependencies` for resolved groups and remaining opaque slots. Scalar-writable registers require evidence from the complete physical stream. [Atlas effect bindings and RTL provenance](spec/sw.py)

[Simulator configuration](sims/) · [Source provenance](provenance/)

## Evaluate row operations

All ten BF16 tables are available offline in [provenance/tables](provenance/tables).
Seven are exposed as standalone vector mappings. The ISA also defines base-two
exponential, cube and base-two logarithm as internal operations. Each file contains
the measured output words for all 65,536 inputs. The file name is the SHA-256 of
the uncompressed words. See [the measurement pins](provenance/sources.json) and
[the exhaustive replay](../../../tests/integration/contracts/test_native_command_probes.py).

```sh
merlin design inspect examples/designs/atlas/spec --check-tables
```

[nums.py](spec/nums.py) declares each table and the sign behavior of square and
square root. The latter gives 1 for either sign of 1. Treat it as the declared
hardware operation. A rewrite from a language square root needs an input-domain
proof. Inspection also lists missing whole-model quality requirements. An open
checkpoint, evaluation roster or acceptance bound blocks model scoring.

```python
import numpy as np
from merlin.contracts import load_design
from merlin.verification.row_programs import RowPrograms

rows = RowPrograms(load_design("examples/designs/atlas/spec"))
evaluate = rows.evaluate

x = np.array([[0, -0., -1000, -np.inf]], dtype=np.float32)
assert evaluate("softmax", x).tolist() == [[0x3f00, 0x3f00, 0, 0]]
```

The [reference](../../../src/merlin/verification/row_programs.py) accepts FP32 or raw BF16 rows and returns BF16 words.
For `residual_add`, pass raw BF16 tiles of the same shape as `data` and `residual`.
It reuses the truncating `bias` mapping with two tile inputs to `VADD_BF16`.
Pass the exported `epsilon` for `layer_norm` and `rms_norm`.
Both GELU approximations use `gelu_tanh`, with two multiplies for the cube.
For `sigmoid` and `silu`, subtract the input from zero, floor at -128, apply VEXP, add one, and take the reciprocal.
SiLU multiplies this gate by the original input.
For a sinusoidal embedding, compute `angle = evaluate("phase", steps, frequencies=freq)` once.
VMUL rounds both operands before multiplication.
Pass the BF16 words to the unary tables with `evaluate("sin", angle)` and `evaluate("cos", angle)`.
The software view lists each program's inputs and ordered instructions in `row_programs`.
For a row that does not fill one tile, `rows.span(program, width)` generates the program for that width from the same declared stages.
Each reduction produces one BF16 word per register pair before reducing the partials.
The unary references contain every little-endian BF16 output in input word order.
With the pinned reference submodules of atlas-torchao `eea3fae` initialized and its `src` on `PYTHONPATH`, run `python tests/integration/contracts/check_lane_tables.py` to compare all words.
VSIN and VCOS use Penguin `6184baa` RTL words.
Atlas-torchao differs on 1,024 encodings per table starting at magnitude 65,536.
The check pins the exact differences across all inputs.

## Expert kernels

The [source manifest](kernels/baremetal.json) selects a Git revision, source files and build dependencies.
Set `MERLIN_CCA_ATLAS_NPU` to an existing checkout for [Tutorial 07](../../tutorials/07-cca.ipynb).
See [source verification](../../../docs/cca.md#the-design-boundary) for the inventory command.
