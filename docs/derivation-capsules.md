# From a design to an OOT capsule

A capsule links one program to its inputs, expected results, legal regions and proof obligations. Use it to reproduce a compiler decision or audit a proposed rewrite.

```text
captured program ──► candidates.json ──► proof-index.json ──► proofs/
       │                 │                     │
       ▼                 ▼                     ▼
CPU reference       regions and guards    certificate and status
```

## Generate and replay

Start with a [new repository](oot-repository-format.md#create-a-starter). The commands below reuse its `SPEC` and `OOT`. The frontend environment needs model2MLIR, PyTorch, TorchAO and `ml_dtypes`. Set the CPU capability before importing PyTorch so capture and replay use the same kernels.

```sh
export ATEN_CPU_CAPABILITY=default
merlin design capsules "$SPEC" --oot "$OOT"
MERLIN_DESIGN_SPEC="$SPEC" python -m pytest -q -rs "$OOT/tests/capsules"
```

The generator publishes `tests/capsules/` once. Use a fresh repository to regenerate. To check certificates during generation, add `--lean-project "$LEAN_MLIR" --lake "$LAKE"`. For floating-point queries, use `--z3 "$Z3"`. Set `MERLIN_LEAN_PROJECT`, `MERLIN_LAKE` and `MERLIN_Z3` for fresh checks during replay. A certificate marked `emitted` still needs a Lean kernel check.

| Extra input | What it adds |
| --- | --- |
| `--program PATH` | An individual MLIR program |
| `--bundle PATH` | Prepared phases bound to the supplied bundle |
| `--section-bundle PATH` | Up to three rank-two contraction sites per declared application phase, favoring distinct shapes |

Section tests use live operands and outputs from the parent phase. Repeat a flag for additional inputs. For one candidate report outside the suite, run `merlin design candidates "$SPEC" input.mlir --proof-out out/proofs`.

## What the OOT receives

| Under `tests/capsules/` | Evidence |
| --- | --- |
| `index.json`, `proofs/` | Design and source digests, case origins, Lean definitions and checker status |
| `operators/` | [ATen witnesses](design-derivation.md), programs emitted from each region row, CPU outputs, imports and expected refusals |
| `calibration/`, `quantization.json` | TorchAO recipes, scale choices, bundle identities and numerical checks |
| `sections/` | Parent phase and site, live operands and expected output |
| `tiles/`, `convolutions/`, `floating/` | Applicable packing, window and ordered reduction tests |

Only applicable cases appear. Hardware runs require an implemented backend and a simulator. Their evidence belongs in `tests/hardware/`.

## What the proofs establish

| Claim | Boundary |
| --- | --- |
| Fusion or dispatch | A partition composes disjoint regions provided each preserves its live inputs, outputs and state. The compiler checks the SSA and effect guards. |
| Scaled readout | At a fixed finite scale, the model checks conversion, binary32 multiplication, rounding and clipping. Moving ReLU through narrowing also requires a nonnegative scale. |
| Calibrated byte exit | The multiplier rounds the ratio of accumulator step to output step to binary32. A mismatched code anywhere in a checked column interval rejects the combined multiplier. |
| Floating-point tile | The solver compares one step over its declared exponent and accumulator domain. A separate certificate compares the ordered reduction against captured BF16 words. |

Model accuracy, physical execution and timing each need independent evidence. See the [capsule builder](../src/merlin/testgen/capsules/generate.py) and [source pins](../sources.lock.json).

## Use proofs to reduce repeated arithmetic checks

With operand magnitudes bounded by `A` and `W`, a dot-product prefix of length `L` has magnitude at most `L × A × W`. For signed bytes, a 16-term panel is bounded by `16 × 128² = 262,144`, inside a signed 20-bit partial sum. Check longer reductions against the accumulator width separately.

```sh
merlin design prove-prefix "$SPEC" --mapping matmul \
  --smaller-k 15 --larger-k 64 --out out/scratch/prefix-proof \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

The same arithmetic bound covers the shorter prefix. Keep a native tail test for padding, addresses and stores. Cite `prefix-proof.json` with the mapping, design digest and checked definitions.

## Verify a backend in stages

Read `candidates.json` beside `proof-index.json`. A conditional entry lists its assumptions. An empty partition leaves the program on the host. If `complete_for_rules` is false, check the enumeration limit and unmatched sites before interpreting counts. Even a complete search may find no legal device region.

### Gemmini raw tiles

[Standalone translation validation](oot-repository-format.md#standalone-historical-replay) follows the placed input through tile IR, ISA fields, LLVM and the RV64 object. The verifier covers straight-line DIM16 signed products and adjacent products sharing weights. It assumes stable inputs, disjoint outputs and the modeled instruction and fence semantics. Tails, convolution, scaled exits and mixed host/device models need separate checks.

## Build the generated dialects

With `MLIR_DIR` pointing to the installed MLIR CMake package, build the generated verifiers and check the encoder.

```sh
cmake -G Ninja -S "$OOT/dialect/isa" -B "$OOT/build/dialects" -DMLIR_DIR="$MLIR_DIR"
cmake --build "$OOT/build/dialects"
MACHINE_OPT="$OOT/build/dialects/machine-opt" python -m pytest -q "$OOT/tests/machine"
```

## Using the evidence in a compiler experiment

Publish a catalog for a captured bundle without interpreting the whole program on the CPU.

```sh
merlin oot dispatch "$OOT" "$APP" --design "$SPEC" --publish "$BUNDLE" --discovery-only
```

Read `dataflow.json` for every result and use, then `discovery.json` for coverage. The [dispatch policy](dispatch-selection.md) selects only legal alternatives. The agent implements reusable conversions and passes in the OOT.

For an independent numerical panel, use `merlin design study-quantization --help`. To check matching design and capture digests across the dialect, functional tests and optional performance receipts, use `merlin design study-readiness --help`. Review `blockers` on failure.
