# Deriving compiler artifacts from the four design views

The design author supplies typed arithmetic in `nums.py`, a primitive with its index maps and physical controls in `sw.py`, the wire layouts in `isa.py`, and workload bindings and quality criteria in `app.py`. Index maps, readout bindings, readout paths and regression budgets are optional view fields; Gemmini declares them. The reader validates the field widths, scale grouping and selector values against the ISA inventory.

## Machine dialects

Generate into a fresh directory. Both emitters consume one descriptor and use unsigned encoded field values. The instruction word and each source-register payload have separate namespaces. Config selectors have singleton domains. Emitting a disabled config encoding demonstrates representation only.

```sh
spec=examples/designs/gemmini/spec
merlin design machine "$spec" --out "$TMPDIR/gemmini-machine"
cd "$TMPDIR/gemmini-machine"
cmake -G Ninja -S dialect/isa -B build -DMLIR_DIR="$MLIR_DIR"
cmake --build build
build/machine-opt --encode tests/machine/all.mlir
MACHINE_OPT="$PWD/build/machine-opt" python -m pytest tests/machine
```

The native tool parses native MLIR and emits decimal words. The registered xDSL operations supply `encoded()`. Tests compare both encoders at the field boundaries and require both verifiers to reject invalid inputs. The Atlas integration test also accepts `ATLAS_HAND_REPO`, `ATLAS_EMIT`, and the generated Atlas `MACHINE_OPT`. It compares the 99 decoder masks and two sets of hand-assembled instructions against the generated encodings.

## From Python calls to device candidates

```sh
merlin design workload "$spec" --case partial_tiles --scaled --out "$TMPDIR/scaled"
m2m capture "$TMPDIR/scaled" --format as_authored --out "$TMPDIR/bundle"
m2m coverage "$TMPDIR/bundle" > "$TMPDIR/aten.json"
merlin design coverage "$spec" "$TMPDIR/aten.json" "$TMPDIR/bundle"
merlin design candidates "$spec" "$TMPDIR/bundle/programs/forward/model.mlir"
```

Install model2MLIR in the capture environment and Merlin in the analysis environment. The bundle is the boundary between them. `as_authored` preserves an explicitly programmed mixed-integer workload without applying a separate quantizer. Use the default for raw accumulator output. Use `--batched` for two independent products expressed with standard `torch.bmm` and signed widening.

The registry report counts overloads in the installed PyTorch build. For a captured call, it records argument dtypes, shapes, strides, scalar arguments and FX ancestry. Merlin joins this information to verified MLIR and reports the original sites in each matched region. PT2E can replace a framework node by a different graph. The coverage report counts original matches and deployed matches separately. Hardware execution is a further test. Pass the independent Spike grader’s `device-witness.json` to `design coverage --execution` to attach its result to the exact bundle, prepared program and region. For exploration beyond observed sites, install model2MLIR's `coverage` extra and use `m2m probe-aten mm bmm addmm --limit 2 --out DIR` to evaluate the upstream sample inputs.

The shared rules inspect index maps, SSA uses and scalar equations. A raw product requires a zero initializer, signed widening, a bounded inner reduction and sufficient storage. The scaled readout accepts an ordered binary32 multiply by a uniform scalar with a proven finite binary32 product, round-to-nearest-even, signed saturation and a cast. Scalar expressions are composed across single-use, identity-indexed maps. A broadcast i32 bias can preload the accumulator. A positive multiplier lets the readout implement a preceding integer ReLU. A second use keeps a live intermediate outside that fusion. Equal immutable tile operands also allow examination of adjacent shared-tile dispatches. The report lists the supported rules, the partitions and whether enumeration exhausted its bound. Scheduling and measured performance require independent evidence.

Gemmini's `tests/design/test_raw_matmul.py` generates each matrix case with raw, fused and batched products, captures through model2MLIR, calls the OOT conversion on prepared MLIR and builds a RISC-V object. It checks the object's command classes and compares the Spike outputs with widened integer arithmetic. The simulator fixture takes `MERLIN_DESIGN_SPEC`, `GEMMINI_HEADERS` (the gemmini-rocc-tests root), `RISCV_TOOLS` (GCC, Spike, Gemmini extension and pk), and `ATEN_CPU_CAPABILITY=default`. This conversion currently realizes single complete matrix regions.

## Capture and regression

```sh
merlin design workload "$spec" --case partial_tiles --linear --out "$TMPDIR/layer"
merlin design recipe "$spec" --mapping matmul --calibration-count 8 > "$TMPDIR/layer.json"
m2m capture "$TMPDIR/layer" --format int8 --recipe "$TMPDIR/layer.json" --out "$TMPDIR/layer-int8"
merlin design recipe "$spec" --mapping matmul --workload tiny_llama
merlin design capture "$spec" --mapping matmul --workload resnet50 \
  --m2m-python "$M2M_PYTHON" --set calibration="$CALIBRATION_IMAGES" --out "$TMPDIR/study"
merlin design regress "$spec" --workload resnet50 --selection evaluation.json
```

The capture command derives a `quant_recipe`, runs the ordinary TorchAO PT2E producer, checks the application phase roster, prepares the bundle, and records candidates and input identities. It also accepts a layer workload bound through the same application declarations. Stored-weight recipes derive signed W8A8 contracts, accumulator bias and RNE readout. Runtime activation contractions use per-head calibration only for applications that explicitly supply plane counts and site-quality bounds. Historical release recipes remain separate numerical profiles.

For regression, `evaluation.json` binds `design_sha256`, `workload`, `split`, the pinned `evaluation_manifest`, the model2MLIR `capture_manifest` (bundle.json), and a `samples` object. The capture interface supplies the required result names, dtypes and shapes for every phase, including carried state. Every file pin contains `path` relative to the selection and `sha256`. Each sample has its frozen `input` ID, `input_file`, and ordered `invocations`. Supply a distinct `noise_seed` for each required noise draw. Every invocation supplies `phase` and the complete `actual` and `deployed` NPZ outputs. Judged invocations also supply `fp32` and `baseline` NPZ files using the same output keys. Optional `layers` bind a layer name to its actual and deployed tensor archives. TinyLlama samples bind a `prefill_input` NPZ containing the actual prompt under `tokens`. The grader verifies it against the frozen corpus and reads the subsequent target IDs directly from that corpus. An optional `continuation` archive must match those IDs.

Integer/bool values, output dtypes, shapes, and all deployed outputs are checked exactly. Layer comparisons default to exact and accept explicit floating tolerances in the numerical view. Quality checks use the application's cohort and metric direction. TinyLlama perplexity scores the final prefill distribution and all but the last decode distribution. It remains report-only in the Gemmini application. This comparator checks supplied arrays. The producer of those arrays owns execution and recurrent-state binding evidence.

## Interpreting ATen coverage

Follow a [worked derivation from the scalar MAC and readout to a tested ATen dispatch](semantic-equivalence.md).

An overload is a starting point for finding examples. The unit of a support claim is a call with operand restrictions. For example, an i8 input to a PyTorch matmul can have a different result width from a matmul on inputs explicitly widened to i32. The original overload alone cannot determine whether either call implements the accelerator equation.

1. Snapshot the installed registry with its overload schemas. Record observed calls before decomposition, including shapes, strides, promotions and scalar constants. A registry entry with zero observations is an open coverage question.
2. Use the upstream decomposition and frontend arithmetic to expose products, broadcasts and scalar operations. For example, the frontend moves an identity-indexed signed extension into the multiply body of a widened bmm. A plain i32 product has different operand semantics and does not pass the signed-byte guard.
3. Match the reduction equation, index order, zero initializer, signed widths, tile capacities and accumulation bound. A rank-three product with a shared outer index becomes a sequence of independent two-dimensional products. Check each live consumer against the declared exits. Preserve the intermediate when it has another user. A shared immutable RHS permits an additional two-product candidate when both results fit.
4. Enumerate compatible regions with the host choice at each contraction. An entry under `regions` means a subexpression matched. A `partition` describes a joint choice. The limit controls the number of partitions, and `complete_for_rules` reports exhaustion of this rule set. The current rules cover static matrix products, a uniform scaled exit, column bias, ReLU and adjacent tile reuse. They do not enumerate arbitrary affine rewrites or every mathematical equivalence.
5. Compile and grade a Python witness on the target. The execution receipt binds a specific device region, program and output comparison. A matched region inside a composite operator provides evidence for that region. Claim whole-operator lowering only when every live operation in the operator has a legal realization and the assembled result passes. The same requirement applies to a complete model, including recurrent state and host work.

To grow coverage, take an unobserved overload from the registry or an observed operand pattern with no matching region. Probe the upstream samples, inspect their verified MLIR, and add an equivalence to the shared library only when its shape, numerical and memory preconditions can be expressed. Pair each new equivalence with a positive execution and a nearby negative case, such as a different rounding mode. A new hardware fact belongs in the target views only when the current declarations cannot distinguish the legal case from the illegal one.

## Relationship to the paper backend

The complete-model donor study selects Gemmini commit `7cd030e13360fd0961bd83fa288bd9009ba813df` on `paper/refinement/exo-kernels-4plus4h`. Its `experiment/protocol.json` specifies 89 benchmark case IDs and completed-call target cycles on FireSim. Its `compiler/tuning.json` selects, among other decisions, capacity-based dense scheduling, grouped-column RHS prefetch, RHS amortization, ready readout and resident compute epochs. Those are selected schedules for that experiment. This reconstruction enumerates a smaller set of legal dispatches and assigns no timing rank. The old interface-level numerical tests remain independent references for backend arithmetic.

The recipe donor is the full-model repository at `e7df771e8d21a51d4a21a6eeaa50c1baa17a0006`, under `examples/gemmini/protocol/recipes`. Its native-speed profiles include grouped W8A8 readouts and workload-specific activation policies. The current generated recipe obtains weight grouping and accumulator exits from the software and numerical views. Calibration counts, runtime-product precision choices and explicit quality bounds come from the application. Additional historical schedule and recipe variations can be evaluated as distinct conditions.

The matching package versions for the commands above are model2MLIR `102a67d8dbfd8f53cca895ce8e81cdbaec9b76b4` and the Gemmini OOT backend `cbf9d1a851b28d07c5f68a0c876b959b113a28bb`. The Atlas comparison uses handwritten commit `4ecd6947edc5dfe7724fc69b1ec7f395fe01d5ae`. The ISA view generates the physical operations and ordinary stream verifier. The software mapping and numerical policy together supply a typed virtual MXU0 matmul. Set `ATLAS_OPT` and `TILE_OPT` alongside the assembler paths above to compare both native type signatures. The arithmetic regression uses the pinned donor's exact-rational dot product. DMA scheduling and hardware issue timing remain backend responsibilities. [Atlas generation and execution](../examples/designs/atlas/README.md#generate-and-run-the-two-dialect-levels)

## Checking the historical tests from PyTorch

The Gemmini OOT test suite can read the paper's frozen `cases.json` and fixture binaries. It constructs PyTorch modules from the declared products, convolution geometry, operand sharing and exits. For each output it checks the name, dtype, shape and bytes against the paper's independently generated NumPy reference. The catalog digest is `3b75c1bed23621764cbe5e7196f4c90d91da34ab0b46f8b67de1b39f15f8336e`. It covers 89 cases across the main suite, dense sweep, SAME and VALID convolution sweeps, and QK and PV attention sweeps. This corpus belongs to the evaluator. It adds no operator names or historical cases to the target spec.

Run the OOT test `tests/design/test_paper_cases.py` with `GEMMINI_PAPER_STUDY` and `MERLIN_DESIGN_SPEC`. The adjacent `paper_cases.py --native` runner also checks host machine code compiled from model2MLIR output. Feed its artifacts to `paper_device.py` to test complete programs with the current Gemmini backend on Spike. The 2026-11-29 replay matched all 774 outputs at the eager, exported and native-host stages. The device backend executed 20 raw matrix cases and matched all 826,624 i32 elements. It refused 24 multi-output programs and 45 single-output programs for which it could not lower the complete graph.

For model placement, compare each captured phase to the donor's selected device interface roster and call list. Use the reduction geometry and its multiplicity for a first check, then compare the input layout, output dtype, epilogue order and shared inputs before claiming fusion equivalence. For example, the selected ResNet50 forward has 54 device calls, including 32 convolutions with bias, per-column scale and ReLU exiting to i8. A raw dot match accounts for the multiply-accumulate portion of each such call. Reproducing the old device boundary also requires those three epilogue operations.

The October CCA-EXO-R3 final campaign has a separate frozen roster of 158 obligations. The Gemmini OOT runners under `tests/design/campaign_*.py` reconstruct its 109 core entries, 40 scalability capsules, three connected programs and six model phases in PyTorch. The historical manifests and replay programs belong to the evaluator. The four authored target files do not need additional entries for these cases. The generated `out/design-derivation/historical-replay/campaign/README.md` links each archived grade to its new comparison and the checked artifacts.

All 158 PyTorch reconstructions reproduced the historical logical outputs. Fresh model2MLIR conversion produced 146 verified modules with zero opaque calls, and 103 were also executed as native host code. The other 12 replayed original archived model graphs. TinyLlama prefill provides a counterexample to treating a mathematically equivalent decomposition as numerically exact. Its original quantized graph reproduced the saved logits and KV cache. Expanding 22 SiLU calls to a sigmoid and multiply reproduced the archived prepared graph's differing outputs.

The retained core ELFs provide a separate device check. All 102 were rerun on the original Gemmini Spike runtime. The 96 exact cases matched elementwise and the six scaled residual cases stayed within their declared integer error bounds. The October final grader had no completed end-to-end device quality measurement for the six model phases. One captured invocation supplies a framework regression for each phase. Perplexity, accuracy, rollout quality and timing still require the applicable dataset or session and backend execution.

The October 26 fresh4 and fresh5 campaigns also retained a distinct 159-core suite. Its two rosters use the same numerical fixtures. The separate OOT runner `tests/design/campaign_early.py` checks both roster hashes and the fixture fingerprint before executing the original or reconstructed PyTorch operations. The two historical cohorts share 100 case IDs. The final-campaign backend audit found candidate regions in 121 of the 146 newly generated MLIR programs. Four complete programs lowered and passed on Spike with the rebuilt OOT backend. In 49 other rows an otherwise complete raw matrix product received the weight as its first function argument, while the backend requires the activation first.

### Workload-derived tests in a generated OOT

The Gemmini section producer in the OOT's `tests/design/workload_sections.py` takes a `merlin design capture` study. It resolves the workload and phase through `app.py`, verifies the stored design, bundle and prepared IR hashes, and samples connected signed matrix products with a direct signed-to-float cast. It evaluates the complete parent phase on its recorded arguments and saves the two input tensors and both observed results at each sampled boundary. Eager and exported PyTorch, and interpreted model2MLIR output, must agree exactly before the tests are published. To materialize a public suite in a starter, use `OOT/tests/workload/resnet50` as the output. Run `pytest OOT/tests/workload/resnet50/test_sections.py` to replay the exported tests. The generator's section pattern is separate from the target's four authored files.

For a Gemmini OOT, `merlin oot new DIR --target gemmini --flavor xdsl --levels tile,isa --design examples/designs/gemmini/spec` generates both machine and functional tile dialects. The tile generator uses the same numerical proof as dispatch discovery. A raw tile is available when the scalar equations implement signed i8 multiplication and i32 accumulation and every partial sum fits. Building `dialect/isa` with the CMake command above produces both `machine-opt` and `tile-opt`. Run `build/tile-opt tests/tile/matmul.mlir` and `MACHINE_OPT="$PWD/build/machine-opt" python -m pytest tests/machine tests/tile` inside DIR.

Representative workload capsules are added when a capture is supplied to the section producer. Whole-phase OOT grading uses the complete evaluation bundle and its independent outputs. [OOT format and grading](oot-repository-format.md)

## Generate test obligations and search the installed ATen registry

In the model2MLIR capture environment with Merlin on the Python path, run the following from the Merlin checkout. The command takes a design and a fresh destination. It needs no application test-case names, operator list, or optional PyTorch OpInfo dependencies.

```sh
export MERLIN_DESIGN_SPEC="$PWD/examples/designs/gemmini/spec"
merlin design support "$MERLIN_DESIGN_SPEC" --out "$TMPDIR/gemmini-support"
python -m pytest -q "$TMPDIR/gemmini-support/tests"
```

The executable scope is static signed i8 matrix contraction with a bound raw i32 exit. The search enumerates the installed ATen schemas, selects functional calls with two required tensor positions, optional trailing arguments at their defaults and one tensor result, then tries tile-derived asymmetric matrix and batched shapes using metadata-only tensors. It probes both direct i8 operands and explicit i32 widening. A compatible result signature advances to eager CPU execution, model2MLIR export, interpreted MLIR execution, and semantic dispatch discovery. The independent design arithmetic supplies expected values. An operator match requires attribution to the original exported call. The report differentiates opaque exports, numerical failures, equivalent samples with unmatched IR, and matched regions. None of these host-side stages runs the target device.

The generator derives additional obligations from the tile, bound readout paths, column-bias controls, single-use and retained-operand rules. Numerical witnesses include signed half ties and saturation. A negative fusion test must retain the underlying raw contraction. Unbound exits and mappings outside the implemented domain appear in the report. The command returns a nonzero status for unmet obligations or an unprobed mapping and preserves the report for inspection.

Read the generated README for per-overload results. Each published test case has a replayable PyTorch export, independent tensor outputs, MLIR and candidate regions. PyTorch replays work in the author environment; the matcher tests additionally use Merlin and `MERLIN_DESIGN_SPEC`. Pass one or more `--bundle DIR` arguments to also join observed workload ATen sites to discovered regions through the existing model2MLIR coverage interface. The bounded search establishes evidence for individual operand signatures. Additional ranks, dtypes, argument counts, aliasing or mutation, nondefault arguments and other numerical primitives need separate generators or workload evidence.

## Inspect fusion, device boundaries and host fallback

Run these commands from Merlin in the model2MLIR capture environment. Each output directory must be fresh.

```sh
spec=examples/designs/gemmini/spec
merlin design workload "$spec" --case partial_tiles --scaled --out "$TMPDIR/scaled-workload"
python -m m2m.cli capture "$TMPDIR/scaled-workload" --format as_authored --out "$TMPDIR/scaled-bundle"
merlin design dispatch "$spec" "$TMPDIR/scaled-bundle" --out "$TMPDIR/dispatch"
```

Open the generated README and select a program. The matcher visits integer contractions in prepared MLIR and checks the bound arithmetic, widths, storage and exits. It follows SSA uses to test whether the column bias, rectifier and rounded, saturating readout can be absorbed in order. Two products can share a dispatch when their operand identity, tile storage and retained side satisfy the residency rule. Every accepted region lists its operation indices, mapping, exit and parameters. The partition enumerator combines compatible regions, including the all-host choice. Its limit and completion flag describe the five implemented rules on this particular program.

For any partition, take the union of its regions' operation indices to see what goes to the device. The remaining computation stays in the host graph for that partition. The report illustrates this using the enumerated partition covering the most operations, breaking ties by fewer dispatches. A row marked `host_by_choice` has a device alternative. A row marked `host_under_current_rules` has no discovered region covering it. Constant, empty-tensor and return operations have a separate plumbing label. These are prepared-IR boundaries. Later lowering can fold a splat or eliminate a materialization. The SSA values listed at the boundary do not measure DMA transfers.

Pass `--execution RECEIPT` for each trusted evaluator record to attach device evidence to its exact design, bundle, phase, prepared IR and region. Read `execution_receipts_by_region` in the program and the referenced records in `dispatch.json`. The same placement accounting is written to `tests/case-*/placement.json` by `merlin design support`. In a quantized capture the operation provenance belongs to the deployed FX graph. The original and deployed inventories are retained separately. An empty site join means that attribution is unavailable.

## Compare actual TorchAO quantization profiles

```sh
merlin design workload "$spec" --case partial_tiles --linear --out "$TMPDIR/linear-workload"
merlin design quant-search "$spec" --mapping matmul --workload "$TMPDIR/linear-workload" \
  --calibration-count 8 --out "$TMPDIR/linear-quantization"
```

For a model declared in `app.py`, pass its workload ID, for example `--workload resnet50`. The application supplies the capture name, expected phases, calibration count and any declared runtime-product policy. Model assets and calibration data must be available to model2MLIR. Its ordinary `--set key=value` overrides are supported. Pass `--oot DIR` to compare every recipe with that compiler's declared schemes.

For the bound static W8A8 profile, Merlin derives the integer ranges, accumulator type, weight scale group, bias domain and epilogue from the design. It enumerates histogram and minmax activation observers. For each, model2MLIR runs TorchAO PT2E calibration and conversion and exports its deployed graph. Sites selected by the quantizer, sites integerized, matches found by Merlin, and the OOT's recipe admission are distinct observations. The result includes unchanged floating phases. Each observer directory contains the complete bundle, a per-operation dispatch report and the independent interpreter comparison. The search checks that example inputs and original FP32 outputs match across variants. The calibration count is recorded per phase.

`search.json` reports agreement with FP32 and exactness against the deployed capture separately. Comparing these profiles does not select a winner or qualify a release. Full-session quality uses the dataset, outputs and regression policy via `merlin design regress`. Device execution and timing require the evaluator. Additional quantization schemes and fusion families require corresponding framework and compiler implementations.

To inspect the placement the compiler actually emits for an admitted profile, pass its bundle to the normal lowering entry point.

```sh
merlin lower "$TMPDIR/linear-quantization/histogram/bundle" --design "$spec" \
  --stages --out "$TMPDIR/linear-lowered"
```

Read `forward/placement.json` for the selected contraction sites and `forward/interface.mlir` for the resulting device dispatches interleaved with host operations. This pipeline selects from legal alternatives on normalized IR. Its default checks the resulting interface program against the prepared program on the captured inputs. An OOT agent can supply a different `--plan` to select transforms and placement, then submit the resulting implementation for device evaluation.

### Infer the quantization formats before calibration

```sh
merlin design quant-formats "$spec"
merlin design recipe "$spec" --mapping matmul --format W4A8 --calibration-count 8
merlin design quant-search "$spec" --mapping matmul --workload "$TMPDIR/linear-workload" \
  --calibration-count 8 --format all --out "$TMPDIR/linear-format-sweep"
```

`quant-formats` only reads the spec. Each mapping in `sw.py` identifies its reduction in `nums.py`. Merlin resolves operand, partial-sum, accumulator and result types, matches the scalar multiply-add, sum and readout equations, and checks tile storage. It also follows the declared readout bindings to distinguish a mathematical conversion from an available instruction path. This requires no new entries in the target files.

For the zero-point-zero integer quantizer, let `w` and `a` be logical weight and activation widths. Merlin enumerates every pair from 2 through the signed operand width. Stored weights use `[-(2^(w-1)-1), 2^(w-1)-1]` and activations use `[-2^(a-1), 2^(a-1)-1]`. Those are the quantizer's symmetric-weight and signed-activation conventions. For each pair, Merlin bounds the magnitude of one product by `P = (2^(w-1)-1) * 2^(a-1)`. It checks that `tile_k * P` fits the signed partial-sum, accumulator and result widths. The report gives the maximum reduction length satisfying the accumulator and result bounds. The bound assumes a zero initial accumulator. Bias, subsequent rounding, scale selection and the model's acceptable error have separate checks.

Gemmini's 8-bit ports, 20-bit partial sum, 32-bit accumulator and 16-deep tile admit 49 such pairs. W4A8 carries weights from −7 to 7 and activations from −128 to 127 into the byte MAC. Storage width, memory bandwidth and the number of MACs remain properties of the physical implementation. The signed-grid search covers neither packed sub-byte instructions nor binary, nonzero-zero-point or floating quantizers. For declared floating reductions, inspect the exact format descriptors and any declared projection and block-scale policy. Atlas names its FP8/BF16 path. MX-Gemmini distinguishes its selected FP8 projection from the FP6 codebook and FP4 alternatives and records the decoder meshes for each. Their public specs describe the missing arithmetic reference.

`quant-search --format all` takes the intersection of the inferred grids and the static-int8 model2MLIR adapter's capabilities, then calibrates each grid with both observers. An explicit `--format W4A8` selects one pair. Omitting the option preserves the full-width recipe. A narrower activation requires an accumulator exit so the framework can enforce its smaller clamp between layers. The current workload adapter also restricts static-head runtime products to full-width activations. The output records skipped static-head grids and the OOT's acceptance or refusal independently for each recipe. Verification compares the deployed outputs with the integerized program. FP32 agreement is reported separately for model-quality decisions.

### Recover quantization choices from a measured workload

`merlin design quant-dataflow` takes the ordinary full-width recipe and exports the original floating workload. It functionalizes in-place operations, follows the actual tensor readers and proposes sites where changing the quantization boundary would allow integer work between layers. Run it in the model2MLIR capture environment with the workload's model assets available.

```sh
merlin design quant-dataflow examples/designs/gemmini/spec --mapping matmul --workload resnet50
```

The current rules cover statically shaped stored-weight convolutions and linears, same-shape residual adds, global spatial means, and narrowing before an internal max pool. An add can share a calibrated grid when its incoming codes can be summed without intermediate overflow and its readers can consume the result. The reverse walk follows chains of residuals. A mean over a full spatial window can become a dot product with ones. Its channel count and window extent determine required MACs and storage. A positive quantization scale and monotone signed narrowing preserve max order. Where a pool has padding, the matcher requires a preceding ReLU to make zero padding value-equivalent to the framework's padding. A returned wide contraction keeps its accumulator exit. Unknown consumers and unsupported shapes can prevent a match.

The report contains a candidate numerical policy. Applying it changes the quantized reference and requires calibration. Hardware realization of pooling, aliasing, transfers, measured gains and task quality require independent checks. The current model2MLIR adapter can execute the base recipe. Its frontend does not yet implement the historical shared-grid sum, integer mean and explicit output-reader extensions together.

An independent comparison can run after generation. Supply `--compare path/to/recipe.json` and optionally `--capture-record path/to/capture/meta.json` for the single-phase historical capture. The former checks the listed numerical fields and whether historical implementation budgets cover the inferred dimensions. The latter verifies the reference recipe digest and compares inferred exit counts, residual counts and spatial-mean geometry with recorded rewrites. A disagreement returns a nonzero status. Neither reference file is passed to the policy generator.

On the selected November 17 ResNet forward, this recovers 53 requantizing contraction exits, one accumulator exit, 16 shared-grid residuals, one 49-element global mean and a narrowed convolution output feeding the stem pool. The archived recipe uses a 1,024-sample calibration cap and its capture records 260 samples. The historical 71,327,470-cycle figure belongs to the complete recipe and compiler condition. The separate gemmini-mlir combined-v3 common-controller measurement preserves the original controller's gains. Its physical receipt cannot establish how TorchAO observers or calibration data were selected.
