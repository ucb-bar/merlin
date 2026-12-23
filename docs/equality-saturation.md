# Equality saturation and Lean replay

The target author supplies numerical semantics and a hardware mapping in the existing design views. model2MLIR supplies the program. Merlin compares the two and records which source regions admit an equivalent expression. The experiment runs before physical scheduling. Several legal choices may have different costs.

| Responsibility | Location | What happens there |
| --- | --- | --- |
| Target facts and experiment fixtures | `examples/designs/<design>/` | Data formats, tile dimensions, reduction order, physical exit bindings, application choices and design-specific numerical examples. |
| Candidate discovery | [Merlin core](../src/merlin/compiler/discovery/) | Check the numerical contract, typed operands, bindings and access maps. Return the legal matches and their witnesses without changing the input. |
| Rewrite application | [Global transformations](../lib/transformations/global-opt/) | Use the same guards to construct alternative SSA values, form an xDSL equivalence class or materialize a selected program. |
| Mathematical justification | [Shared Lean laws and SSA semantics](../src/merlin/compiler/discovery/proofs/) | Prove the readout, indexed window and row-packing identities parametrically. Readout and row packing also construct typed `lean-mlir` peephole rewrites. |
| Experiment and proof replay | [Experiment driver](../src/merlin/testgen/eqsat/experiment.py) and [certificate writer](../src/merlin/compiler/discovery/certificate.py) | Project the matched IR and design parameters into a concrete theorem, run Lean if requested, and save the graph, alternatives, report, and proof. |
| Downstream execution | The OOT backend | Compile a chosen interface to machine commands and measure it. Numerical results below cover the stated frontend, virtual tile or interface boundary. |

Run `merlin design candidates SPEC PROGRAM.mlir` on prepared tensor IR or a supported virtual tile function. The same core entry point supplies placement, test generation and the OOT compile context. Its `regions` and `partitions` describe direct dispatch choices. When applicable, `grouped_products` describes compatible row or batch groups and `rewrite_candidates` identifies sites that first require a program rewrite. A candidate refers to operation positions in that input. An OOT compiler that applies a rewrite must rediscover legality on the resulting program before dispatch. The report covers the implemented rules and their guards.

For the complete candidate and capsule workflow, including partition proofs, floating-step arithmetic and TorchAO calibrations, see [From a design to an OOT capsule](derivation-capsules.md).

[Ordered placement](dispatch-selection.md#ordered-fusion) also uses xDSL cost extraction over the device cuts admitted by discovery. To inspect a row-packing opportunity on a captured `m2m_contract.tile` program, pass its `model.mlir` to `design candidates` and `design eqsat --rule tile-rows`. The latter verifies each mapping and contract pin before projecting the source calls into the generated virtual dialect. The [Atlas example](dispatch-egraph-plan.md#row-packing) exercises both forms.

## Readout, row packing, and padded convolution

**Round and clamp.** For a scaled signed-byte readout, project the finite value after the binary32 multiply. The readout class starts with the observed source order, or the declared hardware order when running without a program. Match adjacent nodes inside e-classes. Insert a swapped pair when the fixed-point or ordered-bound condition holds, and repeat until no new member appears. Read back operations and actual constant operands from the verified xDSL graph to instantiate each Lean SSA program. The finite binary32 value projection identifies positive and negative zero at the final integer exit. The compiled proofs establish monotonicity of ties-to-even and fixation of integral bounds over exact integer multiples of 2⁻¹⁴⁹. Separate source analysis checks the multiply, conversion, finite domain and live uses. At a lower endpoint of 1.5, moving the clamp across rounding changes the final byte at input zero from 2 to 1. [E-graph search](../src/merlin/compiler/discovery/readout_eqsat.py) · [Compiler admission](../src/merlin/compiler/discovery/contraction.py)

**Row packing.** Start with the concatenation of two static, full-width row slices of tile products. When both use the same weight SSA value and their live row counts fill one tile, take the slices of the inputs, concatenate them, and compute one product on the packed rows. For each output row and column the ordered list of products is identical. The theorem quantifies over the accumulator step, so it applies to per-step rounded and signed-integer accumulation. The compiler checks effect freedom, slice offsets and extents, element types, and hardware tile availability. The experiment extracts both programs and records the number of tile calls in each. [Row rule](../lib/transformations/global-opt/tile_rows.py)

**Padded convolution.** For a static unit-stride, unit-dilation NCHW/OIHW contraction, the source matcher checks signed extension from bytes, zero padding, the affine input/weight/output maps, the reduction body and accumulator initializer. It checks the design's dot-product range before constructing host gathers, a matrix product, and an output view. The e-class contains the original direct convolution and the packed result. The Lean theorem decodes each packed reduction index into channel, kernel row and kernel column. It covers padded accesses and the logical reduction for each spatial output of a batch item. The Python matcher and translation to the Lean projection form part of the trusted boundary. Physical tail lanes and machine execution are checked separately. [Padded-dot rule](../lib/transformations/global-opt/padded_dot.py)

## Run

Set `LEAN_MLIR` to a checkout of opencompl/lean-mlir at the revision in `sources.lock.json`. In its `LeanMLIR` subproject, use the toolchain in `lean-toolchain` and build `lake build LeanMLIR.Transforms.Rewrite.Rewrite`. Set `LAKE` to that toolchain's Lake executable. The optional `--lean-project` checks the revision, runs Lean on the emitted certificate, and records the kernel result. Omitting it produces a replayable certificate with status `emitted`. Outputs require a fresh destination.

```sh
python -m merlin.cli design eqsat examples/designs/gemmini/spec --rule readout \
  --lean-project "$LEAN_MLIR" --lake "$LAKE" --out out/readout
python examples/designs/atlas/experiments/row_packing.py out/atlas-row-packing \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
python examples/designs/gemmini/experiments/replay/validation/eqsat_convolution.py out/conv \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

The [experiment prep notebook](../examples/tutorials/02-experiment-prep.ipynb) generates and replays Gemmini's capsules, including its padded convolution case.

Pass `--program PATH` to `design eqsat` to analyze an existing MLIR program. For a padded convolution, also pass `--rule padded-dot`. For generated virtual tile IR use `--rule tile-rows`. An unsupported operand domain, access pattern, or binding supplies no corresponding proof. Routine `design support` witness generation and three-stage readout admission use the readout e-graph. Core discovery reports padded-dot and tile-row opportunities automatically. The explicit experiments also materialize and exercise the alternatives. Replaying the proof of an extracted region checks its projected equations. Full PyTorch semantics, OOT-generated machine code and hardware time require their own evidence.
