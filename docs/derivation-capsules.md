# From a design to an OOT capsule

Start with the same four design views used by the compiler. The numerical formats and reduction in `nums.py`, the iteration order, storage and readout bindings in `sw.py`, and the field layouts in `isa.py` determine the numerical and machine obligations. An application case in `app.py` supplies a shape and seed for a calibrated layer. The frontend discovers concrete PyTorch operators by screening the installed ATen registry and checking their exported computation. The design author supplies no list of operator names, fusions, or proof scripts.

The binary matrix screen handles two-tensor calls. Additional contraction probes supply the arguments required by convolution, biased products, matrix-vector products and tensor-list APIs. Each checked probe records its operand shapes, CPU PyTorch golden, imported IR, and lowered interface. A matched region can cover part of an ATen call. The interface census shows remaining host operations, and physical execution requires its own receipt.

## Generate and replay

Use the environment containing Merlin, model2MLIR, PyTorch, TorchAO and the floating reference dependency `ml_dtypes`. The design examples use the same commands. Set `SPEC` to the design directory ending in `spec`, `TARGET` to its declared name, and `OOT` to a new repository directory.

```sh
merlin oot new "$OOT" --target "$TARGET" --flavor xdsl --levels tile,isa --design "$SPEC"
merlin design capsules "$SPEC" --oot "$OOT" --lean-project "$LEAN_MLIR" --lake "$LAKE" --z3 "$Z3"
MERLIN_DESIGN_SPEC="$SPEC" python -m pytest -q "$OOT/tests/capsules"
```

The capture frontend and Lean checkout are pinned as `model2mlir-capsules` and `lean-mlir` in `sources.lock.json`. The command publishes to a fresh `tests/capsules` directory once generation succeeds. Repeated `--bundle` arguments include prepared workload phases and record their bundle hashes. Repeated `--program` arguments include supplied MLIR. Use `--section-bundle PATH` to draw up to three rank-two contraction sites per declared application phase. Merlin resolves the capture name and phases through `app.py`, selects distinct eligible shapes first, evaluates the parent on its recorded arguments, and uses the live intermediate values as the test oracle. The published ResNet-50 example uses eight calibration images and the pretrained checkpoint. It covers three sites in one forward pass. A run without a Lean checkout emits replayable certificates with status `emitted`. A kernel-checked run saves the definitions, hashes, and Lean logs. For the floating-step query, `--z3` or a Z3 on PATH records the solver version and the counterexample result. Set `MERLIN_LEAN_PROJECT`, `MERLIN_LAKE` and `MERLIN_Z3` for fresh checks when running pytest.

An agent can request evidence for its own input before or after a rewrite. The generated index identifies the actual MLIR entry and Lean definition for each proposed dispatch and partition.

```sh
merlin design candidates "$SPEC" input.mlir --proof-out proof-run --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

## Build the generated dialects

With the LLVM/MLIR installation available, the ISA CMake project builds both dialect verifiers from the generated TableGen files. In each published OOT the resulting executables live under `build/dialects/`.

```sh
cmake -G Ninja -S "$OOT/dialect/isa" -B "$OOT/build/dialects" -DMLIR_DIR="$MLIR_DIR"
cmake --build "$OOT/build/dialects"
MACHINE_OPT="$OOT/build/dialects/machine-opt" python -m pytest -q "$OOT/tests/machine"
```

The generated machine tests select the encoder mode for the design. For Atlas, `--encode-words tests/machine/all.mlir` checks individual instruction encodings and `--encode tests/machine/stream.mlir` checks the ordered program.

## What the OOT receives

| Path under `tests/capsules/` | Contents |
| --- | --- |
| `index.json`, `proofs/` | The design hash, source hashes, case origins, content-addressed Lean sources, checker status and definitions. Floating designs additionally receive the IEEE floating-point solver query. |
| `operators/` | Registry-discovered PyTorch exports with independent outputs, model2MLIR, and positive and negative match obligations. Shapes exercise an exact tile, a tail, and batching. Source mutations distinguish floor from ties-to-even, fanout from a removable consumer, and retained operands from independent products. |
| `calibration/` | A floating application layer, independently calibrated TorchAO profiles, actual scale/recipe and bundle identities, prepared phases and narrowed output capsules. |
| `sections/` | One selection record per supplied application bundle. Each drawn site pins its parent phase, operation, PyTorch export, live operands and expected output. |
| `tiles/`, `convolutions/`, `floating/` | Applicable numerical cases for row packing, zero-padded patches, and quantized ordered tiles. Each includes executable inputs and output comparisons. |
| Each program's `candidates.json` and `proof-index.json` | The covered operations, checked guards, e-graph, certificate hash and definition for each candidate. A conditional entry records the remaining assumptions. |
| Sibling `tests/hardware/` | Results from a concrete OOT and simulator bound to the exact tested input. These runs require the backend and its toolchain. |

## What the proofs establish

**Dispatch and fusion.** Core discovery computes the byte widths, panel length, total reduction length, operand identities, capacities and region boundaries. Lean specializes bounds for every reduction prefix, wrapping accumulator addition with bias preload, ordered row concatenation, independent paired batches, and immutable reads across non-aliasing writes. For a partition, Lean checks disjoint members and proves composition given preservation of each segment's boundary state. The compiler checks source structure, SSA use/def, effects and bindings. An e-class contains alternatives that return the entire tuple of results and preserve the execution order. Machine execution is separately observable in a backend test.

**Scaled readout.** For each admitted scalar literal, core projects signed i32 conversion, binary32 multiplication with ties-to-even, the source clamp/round chain, the byte conversion, and the scale and control fields obtained by encoding and decoding the declared instruction format. Lean checks totality for all signed i32 inputs at the matched finite scale. For a nonnegative selected scale, a separate theorem covers moving ReLU after narrowing. For a calibrated signed-byte exit, the captured layer supplies its accumulator step and bias codes. A separate output observer derives the output step. The emitted multiplier is the binary32 rounding of their ratio. The generator checks each calibration tensor and a held-out input against eager output quantization, then enumerates every nonnegative accumulator code in the column bounds from the frozen weights, bias and signed-byte input range. A differing code prevents admission of that combined multiplier. The threshold table records each transition and the CPU PyTorch quantizer used for this check. Choosing a calibration observer and measuring model error still require data.

**Integer grids.** The contract gives operand width, accumulator widths and panel depth. For activation magnitude bound A and symmetric weight bound W, a prefix of length L has absolute sum at most L × A × W. The emitted theorem specializes this bound to each admitted grid, the tile and the largest safe total reduction. The capsule tests the first overflowing length separately. A narrow logical grid carried on a byte port has its own range and frontend clamp obligations.

**Floating tiles.** Core recognizes the ordered reduction and its actual two FP8 operand producers in the imported SSA. The quantizer proof checks the clamp, signed-zero flush, half-way threshold and cast on finite f32 inputs. The SMT query searches all normal or signed-zero E4M3FN pairs in the declared exponent range and finite BF16 accumulators for a difference between the host and device step, including signed-zero behavior. The per-case Lean certificate independently computes the ordered fixed-point dot, rounds each update and compares every emitted BF16 word. The virtual tile and the standalone hardware comparison use the same captured inputs. This recipe uses TorchAO's saturated FP8 conversion with unit scale. Model-wide scale choice and quality evaluation remain empirical.

The shared entry point is [core discovery](../src/merlin/compiler/discovery/__init__.py). The [capsule builder](../src/merlin/testgen/capsules/generate.py) consumes those records. Target-specific simulator adapters remain with their design examples.

## Use proofs to reduce repeated arithmetic checks

A reduction proof can cover several test shapes when they use the same mapping and operand range. For a signed Gemmini dot product, each product has magnitude at most $128^2$. A prefix of length $K$ has magnitude at most $K\,128^2$. If that bound fits the accumulator at $K=64$, the same theorem applies at $K=15$. The tool checks the partial-panel bound and the full reduction bound separately, using the widths and tile depth declared by the mapping.

```sh
merlin design prove-prefix examples/designs/gemmini/spec \
  --mapping matmul --smaller-k 15 --larger-k 64 \
  --out out/gemmini-study/prefix-proof --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

Use `prefix-proof.json` to cite the property, mapping, design hash and kernel-checked definitions in a coverage crosswalk. Keep an executed witness at each distinct backend boundary. The proof for `K=15` covers integer overflow. A native tail test still checks padding, address generation and command execution. A residency proof similarly covers the preserved value under a no-write condition. An execution test checks the actual commands, fence, and every exposed result. Simulator measurements establish performance and schedule crossovers.

## Verify a backend in stages

An e-class describes equivalent computations over the same live inputs and outputs, subject to the rewrite guards. Use it to propose schedules, fusions and layouts for one program. Include observable state such as cache updates in each candidate's boundary. Attach a Lean theorem to each admitted rewrite, and check its assumptions against the types, values and effects of the actual program. Two test cases can share an obligation when their proof domains, boundary state and execution requirements agree.

Use translation validation to extend this through the backend. Check that the transformed target IR preserves the source computation, that the scheduled buffers and instructions implement the target IR, and that the emitted image implements the scheduled instruction stream. The currently generated certificates check projected region equations and guarded composition. They assume the backend implements the declared instruction semantics. A complete compiler claim also needs proofs of the missing relations, a declared execution domain, and hardware evidence that connects the RTL and runtime to the model used by those proofs.

### Gemmini raw tiles

`merlin oot validate-translation` takes a placed interface, the corresponding `merlin oot compile` output, and the selected CIRCT facts and command bindings. The maintained Gemmini verifier checks tile operand and result order, decodes the ISA fields, checks the LLVM command sequence, and traces the actual RV64 object's register operands. Lean checks the modeled scratchpad writes, preload and accumulation, output stores, fences, and exact signed arithmetic. The receipt pins the stages and the object tested. [Validation procedure](oot-repository-format.md)

The current proof domain covers straight-line DIM16 raw signed products and adjacent shared-weight products. Its ABI assumes disjoint output buffers and stable input buffers. The command semantics and fence behavior are premises checked separately by simulator execution. Generated proofs for this path do not qualify convolution, tail schedules, scaled exits, or the mixed host/device model path.

## Using the evidence in a compiler experiment

Open a program's `candidates.json` and `proof-index.json` together. A region records its source operation indices, mapping, exit and observed ATen sites. A partition lists the regions that execute on the device together. An empty partition leaves the program on the host. A conditional floating candidate lists the domain obligations that must hold before using the virtual tile. Check `complete_for_rules` before interpreting the candidate count: it is false when the partition enumeration reached its limit or when a contraction site has neither a region nor a refusal. Each refusal names its root operation and a code that says why that site, mapping or exit has no region.

An agent uses this evidence when it implements a conversion in the OOT, chooses a placement or adds a pass. The OOT's `global-opt/` files record its recipe admission and pass choices. Merlin rechecks selected regions against the supplied program. The tests exercise the generated dialects, the source, the independent numerical reference and the available simulator results. Kernel-checked projected equations, an executed simulator case, and a compiled full application each answer a different question. The public experiment starters include working dialects and replayable evidence. Their three conversion hooks still require a backend implementation. See [OOT repository format](oot-repository-format.md) for the grading contract and [dispatch selection](dispatch-selection.md) for comparing legal placements.

Use `merlin oot dispatch "$OOT" "$APP" --design "$SPEC" --publish "$BUNDLE" --discovery-only` to inspect full captures without interpreting them on CPU. `dataflow.json` exposes input values, every result's type, and the source uses, including multi-result operations. `discovery.json` records whether partition enumeration exhausted the current rules. A program can exhaust those rules with an empty device catalog.

`merlin design study-quantization "$SPEC" --panel "$STUDY_PANEL" --out "$QUANTIZATION"` regenerates the numerical witnesses independently of application analysis. Pass `--oot` for Atlas's calibrated provider and `--mxq` for the pinned MX-Gemmini reference. The output includes the authored or rewritten PyTorch graph, independent goldens, the Model2MLIR bundle, and checked placed MLIR. [Numerical walkthrough](../examples/tutorials/01a-nums-to-torchao.ipynb)

Run `merlin design study-readiness "$SPEC" --panel "$STUDY_PANEL" --oot "$OOT" --dialect "$GENERATED" --functional "$FUNCTIONAL" --out "$OUT"` to join the generated dialect checks, application catalogs and replayed tests using their design and capture digests. `GENERATED` contains the generated dialect and its native `verification.json`. Supply `--performance` when the measured performance gate exists. Missing evidence appears in `blockers` and the command exits with status 1.
