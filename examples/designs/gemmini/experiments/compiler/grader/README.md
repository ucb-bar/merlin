# Gemmini compiler grading

[run.json](../run.json) declares tier commands and thresholds. [run-fpga.json](../run-fpga.json) also declares a final FPGA confirmation. Both accept placed MLIR through the `merlin.placed` contract. The grader applies the candidate's shared plan before target compilation.

| Evidence | How it is checked |
| --- | --- |
| Compiler structure | Check the manifest, generated dialects and target passes. Probe unseen products and connected programs through the declared chain. |
| Numerical correctness | Execute sampled programs, the fixed PyTorch panel and the public int8 phase against independent expected outputs on Spike. |
| Layer forms | Execute one product or convolution for every combination of bias, ReLU and exit that the spec allows. A form missing from this tier fails a unit test. |
| Device execution | Verify numerical outputs and product readouts on pinned Annotated Spike. Skip commands on a separate trap run and score only observable elements. Check final fences and output coverage separately. |
| Translation proof | Compile a spec-derived raw DIM16 tile with the candidate. Check its tile, ISA, LLVM and RV64 object, then replay its command schedule in Lean. This check provides advisory feedback. |
| Performance | Compare the fixed dense panel on Annotated Spike. Report untimed cases and require coverage of the cases the baseline timed for a speedup score. |
| Model execution | Compile, link and execute complete development phases. Measure captured contraction sites, independent sections and stitched sections. |
| Held-out behavior | After freeze, check fresh cases, the original paper operands and outputs, and distinct model captures. Run the configured RTL and optional FPGA checks then. |

The grader reads `MERLIN_BUNDLE_RESNET50` for the development capture, `MERLIN_QUALIFY_BUNDLE` for held-out evaluation, and `MERLIN_RTL_FACTS` for command checks. The [study preflight](../../../../../tutorials/02c-coverage-and-study-handoff.ipynb) checks the inputs before launch. For the FPGA variant, the grading host also needs the configured FireSim manager and image access.

Set `MERLIN_FUNCTIONAL_PANEL` to the passing `functional-gate` JSON, `MERLIN_PERFORMANCE_PANEL` to the measured `performance-gate` JSON and `MERLIN_DENSE_PANEL_BUNDLE` to its dense capture directory. Set `MERLIN_PAPER_FIXTURES` to the original catalog and fixture directory and `MERLIN_PAPER_CAPTURES` to the checked PyTorch replays. The preflight pins these inputs. The author and its compiler subprocess cannot read the grader's case files or goldens. To review a single case, use `merlin oot grade-panel COMPILER --kind paper --main-only --case C02`. This checks the exact outputs on Annotated Spike. For paper cycle comparisons use the original FireSim image and counter scope with the original warm-call protocol.

The [exploration study](../study-exploration.json) runs all three stages for each of four levels, with three repeats at GPT-6.1 Sol and high reasoning. `merlin agent study STUDY --prepared-inputs RECEIPT --plan` reports the arm directories and verifies the prepared inputs. Each completed run records its selected commits and final verdict in `stages.json`.

The [paper comparison](../paper-comparison.md) uses separate native, framework, harness and optimization conditions. The same page explains how to prepare the single-run EL3 development variant.

The [qualified cycle-approximate study](../study-qualified.json) starts the first repeat of all four tool levels together. Its public timing witnesses come from `merlin design study-panel --emit-timing-witnesses`. Bind the generated `panel.json` as `MERLIN_DEVELOPMENT_TIMING_WITNESSES`. A worker can inspect the live input and replay its assigned witnesses. Merlin verifies the ABI, checks the PyTorch outputs and observed commands, then times that same ELF. Promotion still requires the full regression and paired timing panels.

After the authoring window closes, run `merlin agent study STUDY --prepared-inputs RECEIPT --out RUN --evaluate-frozen`. The evaluator reads each run's latest promoted tag. Use [the single EL3 development study](../development-el3.yaml) to compare with the paper's four-hour, no-expert-kernel compiler. Set `MERLIN_PAPER_TIMING_REFERENCE` to its `F10-FULL-NOREF-NOCCA` timing receipt. The evaluator compares the original 89 cases on the same pinned Annotated Spike build. Its `paper-coverage.json` includes paired speedup and coverage by family, including the 16 Figure 8 cases (`main16`), with separate columns for the archived FireSim cycles.

Set `MERLIN_LEAN_PROJECT` to the pinned LeanMLIR checkout and `MERLIN_LAKE` to its Lake executable if it is outside `PATH`. The evaluator loads the maintained verifier from the sibling `gemmini-mlir` checkout or `MERLIN_GEMMINI_OOT_SOURCE`. The candidate and its compiler subprocess stay isolated from that checkout. The advisory proof tier reports a missing verifier or tool and saves the certificate under the round's `oot-run/` directory on success. [Proof scope and assumptions](../../../../../../docs/derivation-capsules.md#gemmini-raw-tiles)

Use `merlin oot sims --target gemmini --check` to inspect available engines. Simulator fidelity, toolchain and engine build are part of each performance record. See [simulator configuration](../../../sims/README.md) and [OOT grading](../../../../../../docs/oot-repository-format.md).

## Readiness for a full study

Give every required capability a PyTorch witness and a condition under which the design supports it. Link the witness to the spec, its input and output types, the selected dispatch, and the execution receipt. A supported case must compile, match its independent CPU golden, and show the required device work. Check all live outputs and run refusal tests for unsupported arithmetic, layouts, and unsafe fusion. Track deliberate host work separately from missing device lowerings. A successful capture or interface replay establishes its own step in that chain.

| Scope | Functional gate | Performance panel |
| --- | --- | --- |
| ATen and operator | Replay supported overloads and argument variants. Check the required lowering, including partial offload where the contract allows it. | Use operator-specific shapes and options in the operator panel. |
| Kernel | Check input extremes, bias, readout and scale changes, isolated tails, reduction across tiles, and local storage reuse and spills. | Sweep independent M, N and K axes, single-row decode, aligned steady-state tiles, and sizes on both sides of storage and buffering thresholds. |
| Layer and connected layers | Run captured operators and linked blocks on live values. Check both residual paths, fan-out, multiple outputs, and completion at the boundary. | Use real layer shapes and their option combinations. Include examples such as convolution–activation–pool, residual bottlenecks, and consecutive projections with requantization. Compare complete blocks with and without the selected residency or fusion. |
| Model | Compile, link and run every required phase with live state and held-out inputs. Check deployed PyTorch outputs and the separate task-quality contract against the FP32 reference. | Measure the same end-to-end invocation on baseline and candidate, including host work, layout conversions, transfers, and fences. Record cold and steady-state measurements separately when both matter. |

Build the performance roster from declared applications and RTL storage facts. For Gemmini the selected mesh is 16 × 16, with 256 KiB of scratchpad and 64 KiB of accumulator storage. Compute occupancy for the actual tile schedule, including padding, seed/bias storage, and the number of live buffers. Sweep around the resulting thresholds. Retain each important layer option and hardware regime in the visible roster, and reserve shapes or option combinations as well as input values for the held-out roster. Record case IDs and comparator policy before tuning so every compiler arm sees the same work. [Gemmini configuration](../../../spec/config.py) · [Application declarations](../../../spec/app.py)

The `speed` tier reads the frozen dense selection. `model-families` adds generated layer cases. The full-model stage requires whole-phase execution, scores isolated ResNet-50 contractions and reports section and stitched estimates. For model-level timing, preserve the multiplicities of the stem, identity and projection bottlenecks, pooling and FC. [Current run configuration](../run.json) · [Contraction grading](../../../../../../src/merlin/oot/grading/qualify.py)

### Early tuning in the [EL3 development study](../development-el3.yaml)

```text
Compiler snapshot
  ├─ numerical panel                 ┐
  ├─ biased convolution              │
  ├─ offload probes                  │
  ├─ command checks                  ├─ all eight required for release
  ├─ transfer boundaries             │
  ├─ scaled readout                  │
  ├─ shared projections              │
  └─ small Annotated Spike + gSIM    ┘
             │
             ├─ partial grade → repair + eligible tuning workers → regrade
             └─ complete grade → scored team → model checks → frozen evaluation
```

Use `development_checkpoint()` for public replays, `development_status()` for progress and
`development_result(job=...)` for the result. The driver checks the declared prerequisites
for each provisional worker independently, then compares each merged change against
the current compiler on the same cases. The YAML limits the team to four authors.
The offload and command probes trap accelerator instructions to examine host behavior.
These probes cannot provide accelerator outputs or timing.

Reproduce the small runtime gate from a generated compiler checkout with a valid toolchain.

```sh
merlin oot run "$COMPILER" --fidelity cycle-approx --confirm-engine gsim \
  --families dispatch,dispatch_bias,dispatch_bias_scale,conv \
  --count 4 --max-dim 16 --seed 1 --sandbox --timeout 90 --verdict
```

Each passing case records the ELF digest, RTL status and cycles in
`metrics.profile_by_program[case].runtime_confirmation`. Only model estimates enter the development score.

### When to use each simulator

- Use pinned Annotated Spike to check outputs and collect cycle estimates together. If the model cannot price an executed instruction, a correct case can still lack an estimate. Missing counter bindings fail before execution.
- Run gSIM on small binaries during development to catch runtime and synchronization errors. After freeze, compare paired RTL measurements on the same engine build, memory model, inputs and counter scope.
- Use Verilator as a second RTL implementation for mismatches and selected confirmations. Gemmini's current GemminiRocketConfig declaration offers gsim first and Verilator second. VCS would need its own pinned harness, RTL and memory configuration. Use it when that configuration is a required sign-off target or when investigating reset, X-state, or clocking behavior specific to that flow. The current Gemmini declaration has no VCS option. [Simulator configuration](../../../sims/cycle-accurate.json)

Run a short baseline qualification on the fixed roster before starting the agent study. Use exact outputs for integer contracts and the declared tolerance for floating contracts. Compare performance within each engine across the same fixed cases, retain per-family results and regressions, and confirm final claims on the engine and counter scope they name.

[The exploration study](../study-exploration.json) applies the [run overlay](../run-exploration.json) to the same compiler task. It schedules two study repeats at a time and starts each performance generation from one incumbent. The three workers focus on data movement, scheduling, and fusion. Each gets trait-matched guides and a disjoint set of development cases selected from missing timings, regressions, and the highest cycle counts. The broker replays assigned cases on pinned Annotated Spike.

Generate the scored INT8 readout, shared-projection and convolution probes with
`merlin design study-panel SPEC --facts FACTS --bundle CAPTURE --out ROSTER --emit-performance TIMING_DIR`.
Set `MERLIN_STUDY_TIMING_PANEL` to `TIMING_DIR`. Merlin caches the
PyTorch exports, exact CPU goldens and checked interfaces in that directory.
The qualified study requires at least 0.99× the baseline speed on every case,
as well as the family speedup floor. Both compilers must produce exact outputs
and complete warm-call estimates on pinned Annotated Spike. The candidate must
also show the requested direct window, scaled readout, or shared scaled dispatch
at its host call and device routine. The shared-projection tier checks measured
weight loads. The generated roster includes padded and unpadded spatial windows
and a projection group that crosses the accumulator capacity boundary.

Use `--qualify-baseline` to prepare the six private comparison receipts for
[the qualified study](../study-qualified.json). A receipt requires a complete
warm estimate and checked output for every case. Set each variable to its
`baseline.json` before preparing the study. Preflight checks the input digest,
Annotated Spike build, warm-call protocol, and complete roster. Every arm uses
the same comparators and Merlin's shared host compiler.

| Variable | Qualification command options after the baseline compiler path |
| --- | --- |
| `MERLIN_DENSE_TIMING_BASELINE` | `grade-panel --kind dense --qualify-baseline` |
| `MERLIN_INT8_READOUT_TIMING_BASELINE` | `grade-panel --kind performance --family int8-readout --qualify-baseline` |
| `MERLIN_SHARED_PROJECTION_TIMING_BASELINE` | `grade-panel --kind performance --family shared-projection --require-weight-reuse --qualify-baseline` |
| `MERLIN_CONVOLUTION_TIMING_BASELINE` | `grade-panel --kind performance --family convolution --qualify-baseline` |
| `MERLIN_PUBLIC_PHASE_TIMING_BASELINE` | `qualify --whole-phase --bundle tests/fixtures/frontend/int8 --placement-evidence --qualify-baseline` |
| `MERLIN_MODEL_BLOCK_TIMING_BASELINE` | `qualify --blocks --bundle-env MERLIN_BUNDLE_RESNET50 --sites 2 --seed 20261212 --qualify-baseline` |

The public phase and functional panel collect independent failures after the quick checks pass. Two measurement tiers can run at once after the correctness gates pass. Each gets a copy of the candidate tree, and simulator work uses the shared CPU pool. A stage compares every worker with its starting compiler. [Agentic loop notebook](../../../../../tutorials/03-agentic-loop-experiment.ipynb)

Notebook 02c publishes a fresh dispatch catalog for the selected development capture and runs the exploration preflight. The same catalog can be published from the CLI with `merlin oot dispatch REPO NAME --design SPEC --publish BUNDLE`. Set `MERLIN_DEVELOPMENT_DISPATCH_CATALOG` to its `catalog.json` when preparing from the command line. For `MERLIN_DEVELOPMENT_WITNESS_CATALOG`, use the public `oot/experiment/dispatch/examples/catalog.json` written by [Notebook 04](../../../../../tutorials/04-fusion-and-dispatches.ipynb). The broker exposes the choices in these untuned catalogs. The sandbox keeps grading inputs, reference compilers and prior results outside the author workspace.

The [pilot](../study-pilot.json) runs one EL2 repeat with Sol high. Annotated Spike supplies all performance scores. The performance stage ranks the dense panel with a 0.99× public-phase floor. The full-model stage checks complete-phase outputs and tunes two captured residual blocks on the same operands in both arms, with the same dense and public-phase floors. The held-out whole phase is timed after freeze.

Run preparation before launching the study. `merlin agent study STUDY --prepared-inputs RECEIPT` validates the pinned artifacts, starts each new author from a fresh scaffold, and runs the configured stages. The full exploration study schedules twelve runs, two at a time. Its author turn limit is 30 minutes, and each of its two final paired timing tiers has a 12-hour timeout. These limits apply independently. Total wall time depends on the rounds, simulation time and queueing.

The paired harness warms each ELF once, waits for Gemmini, restores the output sentinels, and times one invocation through its completion fence. The harness checks the resulting tensors after the counter window. It reuses the same read-only inputs and parameters for both invocations. The measured ELF and counter window are recorded in each receipt. Placement evidence checks that observed device MACs cover the sum of `M × K × N` for selected rank-2 integer contractions.

Use `merlin oot qualify --whole-phase --paired --baseline BASE --out DIR` for a bundle and `merlin oot grade-panel --kind paper --paired --baseline BASE --out DIR` for the frozen paper cases. Rerun either command with the same directory to recover missing measurements. `merlin agent status DIR` shows progress for each side. The paper report lists every selected case, including failures and missing timings. The aggregate is available after every selected case has a checked timing on both sides.

### Derive the initial panel

Run the following from the repository root against the extracted facts and a captured application declared in the spec.

```sh
merlin design study-panel examples/designs/gemmini/spec \
  --facts "$FACTS_DIR" --commands examples/designs/gemmini/cca.json \
  --bundle "$RESNET_CAPTURE" --out out/gemmini-study/panel.json \
  --report-dir out/gemmini-study/tables \
  --emit-kernels out/gemmini-study/dense \
  --emit-operators out/gemmini-study/operators \
  --emit-attention out/gemmini-study/attention \
  --emit-quantization out/gemmini-study/quantization \
  --oot "$GENERATED_OOT" --emit-fusion out/gemmini-study/fusion --replay-budget 2
```

Add `--bundle` for each declared application capture. The planner records distinct FX operator argument and result signatures and groups connected MLIR sections by their structural signatures. The Gemmini dense storage screen uses padded extents $\bar M,\bar K,\bar N$. It compares $b\bar K(\bar M+\bar N)$ bytes to scratchpad capacity for $b=1,2$ resident copies of both operands and compares $4\bar M\bar N$ bytes to accumulator capacity. The planner varies one axis at a time and retains the below, at, and above cases as one panel. These are full-residency hypotheses. Segmented, packed, and overlapping schedules need their own allocation guards and measured crossovers.

Run generation in the PyTorch frontend environment. `--emit-kernels` exports seeded PyTorch probes for every selected dense shape, with CPU goldens and checked interfaces. Captured application shapes retain their original site IDs. Use the live operands for application measurements and the original graph for connected sections. `--emit-operators` builds small integer convolution witnesses with the captured kernel, stride, padding, dilation, groups and bias presence. It records the source shapes and the compact shapes separately. Floating captures still need precision admission before the corresponding layers can run on the device.

`--report-dir` writes the full ATen and public `torch.nn` inventories, operand axes and strides, module paths from the saved FX export, convolution options, per-head attention products, section signatures and dense shapes. `operand-shapes.csv` includes every captured tensor port and marks empty, singleton, symbolic and zero-stride axes. `aten-shape-audit.json` uses the installed ATen schemas and FakeTensor rules to infer result shapes, dtypes, layouts and strides from each call's inputs without allocating operand buffers. The saved FX export also supplies the ranges and uses of symbolic values. The planner uses the contraction, broadcast and reduction equations to vary tied dimensions together. Use `--aten-support` to join the results of `merlin design support` to the registry table. The plan JSON includes section SSA edges, phase bindings and the exact spec and RTL fact digests. A checked shape, an admitted dispatch and a native pass are separate facts.

For logical contraction shapes, generate independent M/K/N samples at powers of two below a tile, around the first two tile multiples, and at jointly narrow extents. Compact Conv2d probes additionally vary batch, height, width and channels while keeping the weight and bias axes consistent with group count. `--emit-quantization` varies the observed scale policy, logical input ranges and observer through model2MLIR and caches the checked interfaces. The Atlas provider supplies anchored FP8 capture and MX-Gemmini uses `--mxq` for its pinned FP8 and packed encoders. `--emit-fusion` publishes exact covers and residency alternatives even when a target cannot run them yet. `--timing-engine` and `--timing-budget` measure otherwise identical variants on a declared RV64 engine. An absent native binding or incomplete candidate enumeration remains visible in the receipt.

The output keeps every distinct captured dense shape and selects low-cost panels for coverage of the modeled boundaries. Cost is nominal MACs. The selection uses a greedy cover and removes redundant panels. It records absent applications, floating contractions that still need a precision decision, and cases outside the verified integer arithmetic domain.

For the next selection pass, compare every legal scheduling strategy at the covered boundaries on Annotated Spike. Add points around any measured strategy crossover and retain cases that distinguish tied strategies. `--emit-dense-holdout` derives additional shapes from the tile geometry and visible application anchors and excludes every geometry in the development roster. Freeze the schedule rule before measuring these cases. Report per-family loss relative to the best checked strategy and confirm representative transitions on RTL. The full acceptance claim requires native evidence or proofs over the supported domain and a passing evaluation of every required application phase.

### Select and publish the per-change gates

```sh
merlin design functional-gate examples/designs/gemmini/spec \
  --panel "$PANEL" --panel "$ATTENTION_PANEL" \
  --aten-index "$ATEN_INDEX" --aten-support "$ATEN_SUPPORT" \
  --operators "$OPERATORS" --attention "$ATTENTION" --quantization "$QUANTIZATION" \
  --out "$GATE_DIR/functional.json" --run

merlin design performance-gate --panel "$PANEL" --schedule-results "$MEASUREMENTS" \
  --engine spike-timing --baseline stream_tiles --confirm-engine gsim \
  --holdout-panel "$HOLDOUT_PANEL" --holdout-results "$HOLDOUT_MEASUREMENTS" \
  --out "$GATE_DIR/performance.json"

merlin oot index-study-tests "$GENERATED_OOT" --functional "$GATE_DIR/functional.json" \
  --performance "$GATE_DIR/performance.json"
```

The functional selector covers distinct operator, shape, numerical and placement obligations in the supplied evidence. `--run` replays the selected PyTorch programs and checks the compiled interfaces. The timing selector keeps tile and memory boundary groups, observed schedule reversals and cases that represent material work in declared applications. The full rosters remain available, and held-out measurements stay outside tuning. The OOT test page links the selected cases, sources, goldens and cached interfaces. Add native layer and model receipts with `--native layer PATH` or `--native model PATH` as they become available. See [proof reuse and compiler validation](../../../../../../docs/derivation-capsules.md) for the assumptions under which a proof can cover an arithmetic obligation.
