# atlas-mlir

Merlin out-of-tree compiler starter for atlas (xdsl flavor, `merlin.oot`).

## Dialect levels

| level | dialect | models |
| --- | --- | --- |
| `tile` | `atlas_tile` | Typed tile computations with executable semantics derived from the design contract. |
| `isa` | `atlas_isa` | Instruction encodings, operand constraints and verifier rules derived from isa.py. |

## Conversion chain

`input -> tile -> isa`

The generated driver calls each step in `conversion/<from>_to_<to>/`. The starter
provides conversion entry points. The backend author or agent implements and tests
the rewrites before running end-to-end compilation.

## Global optimization

The OOT driver reads [its pass pipeline](global-opt/pipeline.json). Merlin reads
[heuristic knobs](global-opt/heuristics/knobs.json) and [quantization schemes](global-opt/quantization/schemes.json).
See `docs/oot-repository-format.md` in the Merlin checkout for the integration contract.

## Build and compile

The [OOT manifest](merlin-oot.json) records the build and compile commands.
