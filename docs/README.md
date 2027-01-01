# Merlin documentation

## Start here

- **First run.** [Run Merlin in a browser or with one terminal command](get-started.md). Check the output and trace one placement decision.
- **Concepts.** [How Merlin turns a model into device calls](how-merlin-works.md) explains the compiler boundary. Look up individual terms in the [glossary](#glossary).
- **Hands-on tutorials.** [Try two CPU notebooks in Colab](../examples/tutorials/README.md#run-in-google-colab) or [choose a local tutorial](../examples/tutorials/README.md#choose-a-local-tutorial) by its required inputs.
- **Reference.** Browse [bundled designs](../examples/designs/README.md), [output directories](12-output-directories-and-cache/README.md), [environment variables](13-environment-variables/README.md) and [compiler tests](../tests/README.md).

## Browse by task

Choose a chapter for an overview or follow an individual guide.

## Designs and checks

### 01 · [Describe a design](01-describe-a-design/README.md)

A first design:

- [Example design with one transfer](01-describe-a-design/example-design-with-one-transfer.md)
- [Example design with one computation](01-describe-a-design/example-design-with-one-computation.md)
- [Load and export a design](01-describe-a-design/load-and-export-a-design.md)
- [Lint and inspect a design](01-describe-a-design/lint-and-inspect-a-design.md)

Writing each file:

- [Design declarations by hardware fact](01-describe-a-design/design-declarations-by-hardware-fact.md): which page states which hardware fact
- [Declare sizes, memories and ports](01-describe-a-design/declare-sizes-memories-and-ports.md): `config.py`
- [Declare instruction encodings](01-describe-a-design/declare-instruction-encodings.md): `isa_encoding.py`
- [Extend an instruction layout](01-describe-a-design/extend-an-instruction-layout.md)
- [Reuse vector encodings](01-describe-a-design/reuse-vector-encodings.md)
- [Declare instructions](01-describe-a-design/declare-instructions.md): `isa.py`
- [Declare vector instructions](01-describe-a-design/declare-vector-instructions.md)
- [Declare tile instructions](01-describe-a-design/declare-tile-instructions.md)
- [Declare a sequencer](01-describe-a-design/declare-a-sequencer.md): `isa.py` and `sw.py`
- [Follow matrix panels through a launch](01-describe-a-design/follow-matrix-panels.md)
- [Bind scale and codebook transfers](01-describe-a-design/bind-scale-transfers.md)
- [Declare arithmetic](01-describe-a-design/declare-arithmetic.md): `nums.py`
- [Declare mixed precision](01-describe-a-design/declare-mixed-precision.md)
- [Share lookup tables between designs](01-describe-a-design/share-lookup-tables.md)
- [Declare elementwise mappings](01-describe-a-design/declare-elementwise-mappings.md): `nums.py` and `sw.py`
- [Declare storage, transfers and timing](01-describe-a-design/declare-storage-transfers-and-timing.md): `sw.py`
- [Choose a software interface](01-describe-a-design/choose-a-software-interface.md)
- [Bind an array to its instructions](01-describe-a-design/bind-an-array-to-its-instructions.md)
- [Declare engines and paths](01-describe-a-design/declare-engines-and-paths.md): `dataflow()` in `sw.py`
- [Declare vector lanes and thread groups](01-describe-a-design/declare-vector-lanes-and-thread-groups.md): `dataflow()` in `sw.py`
- [Declare lane arithmetic and mask updates](01-describe-a-design/declare-lane-arithmetic-and-mask-updates.md): `isa.py`
- [Declare applications](01-describe-a-design/declare-applications.md): `app.py`
- [Describe a system](01-describe-a-design/describe-a-system.md): `sys.py`
- [Check memory fit and schedule feasibility](01-describe-a-design/check-memory-fit-and-schedule-feasibility.md)

### 02 · [Indexed equations](02-indexed-equations/README.md)

- [State and rounding in indexed equations](02-indexed-equations/state-and-rounding-in-indexed-equations.md)
- [Match a program against indexed equations](02-indexed-equations/match-a-program-against-indexed-equations.md)
- [Choose among instruction matches](02-indexed-equations/choose-among-instruction-matches.md)
- [Limits of indexed equation matching](02-indexed-equations/limits-of-indexed-equation-matching.md)
- [Check floating-point equations](02-indexed-equations/check-floating-point-equations.md)

### 03 · [Check a design against hardware](03-check-a-design-against-hardware/README.md)

- [Compare a design with elaborated RTL](03-check-a-design-against-hardware/compare-a-design-with-elaborated-rtl.md)
- [Test each instruction on a simulator](03-check-a-design-against-hardware/test-each-instruction-on-a-simulator.md)
- [Inventory the bundled designs](03-check-a-design-against-hardware/inventory-the-bundled-designs.md)
- [Independent checks of the bundled designs](03-check-a-design-against-hardware/independent-checks-of-the-bundled-designs.md)
- [External references of the bundled designs](03-check-a-design-against-hardware/external-references-of-the-bundled-designs.md)
- [Check consecutive starts of a sequencer](03-check-a-design-against-hardware/check-consecutive-starts-of-a-sequencer.md)
- [Check the timing of memory loads](03-check-a-design-against-hardware/check-the-timing-of-memory-loads.md)
- [Check a design with whole models](03-check-a-design-against-hardware/check-a-design-with-whole-models.md)
- [Check binaries against their placed programs](03-check-a-design-against-hardware/check-binaries-against-their-placed-programs.md)
- [Check rounding when sums are split](03-check-a-design-against-hardware/check-rounding-when-sums-are-split.md)
- [Check commands against a system](03-check-a-design-against-hardware/check-commands-against-a-system.md)
- [Check handoffs across control flow](03-check-a-design-against-hardware/check-handoffs-across-control-flow.md)
- [Check when written data becomes readable](03-check-a-design-against-hardware/check-when-written-data-becomes-readable.md)
- [Check memory shared between hardware threads](03-check-a-design-against-hardware/check-memory-shared-between-hardware-threads.md)
- [Check loads into memory in use](03-check-a-design-against-hardware/check-loads-into-memory-in-use.md)
- [Check memory ranges of a sequencer](03-check-a-design-against-hardware/check-memory-ranges-of-a-sequencer.md)
- [Replay resident products](03-check-a-design-against-hardware/replay-resident-products.md)
- [Check row issue order](03-check-a-design-against-hardware/check-row-issue-order.md)
- [Check operands held in vector registers](03-check-a-design-against-hardware/check-operands-held-in-vector-registers.md)

### 04 · [Derive tests and proofs](04-derive-tests-and-proofs/README.md)

- [Convolution as a matrix product](04-derive-tests-and-proofs/convolution-as-a-matrix-product.md)
- [Generate tests with proofs](04-derive-tests-and-proofs/generate-tests-with-proofs.md)
- [Package tests from an application](04-derive-tests-and-proofs/package-tests-from-an-application.md)
- [Scope of the generated proofs](04-derive-tests-and-proofs/scope-of-the-generated-proofs.md)
- [Equivalence of regions and mappings](04-derive-tests-and-proofs/equivalence-of-regions-and-mappings.md)
- [Output rounding order and product grouping](04-derive-tests-and-proofs/output-rounding-order-and-product-grouping.md)
- [Find equivalent forms by equality saturation](04-derive-tests-and-proofs/find-equivalent-forms-by-equality-saturation.md)
- [Check a rewrite proof with Lean](04-derive-tests-and-proofs/check-a-rewrite-proof-with-lean.md)

## Compiler, library and running

### 05 · [Lower a program](05-lower-a-program/README.md)

- [Steer lowering with a plan](05-lower-a-program/steer-lowering-with-a-plan.md)
- [Conversion of regions into dispatches](05-lower-a-program/conversion-of-regions-into-dispatches.md)
- [Check a placed program](05-lower-a-program/check-a-placed-program.md)
- [Quantization and its effect on fusion](05-lower-a-program/quantization-and-its-effect-on-fusion.md)

### 06 · [Select dispatches](06-select-dispatches/README.md)

- [Legal dispatch candidates](06-select-dispatches/legal-dispatch-candidates.md)
- [Order of the dispatch search](06-select-dispatches/order-of-the-dispatch-search.md)
- [Measure dispatch candidates](06-select-dispatches/measure-dispatch-candidates.md)
- [Keep an operand on the device](06-select-dispatches/keep-an-operand-on-the-device.md)

### 07 · [Out-of-tree (OOT) compilers](07-out-of-tree-compilers/README.md)

- [OOT compiler inputs and outputs](07-out-of-tree-compilers/oot-compiler-inputs-and-outputs.md)
- [Add an OOT compiler pass](07-out-of-tree-compilers/add-an-oot-compiler-pass.md)
- [Extend another OOT compiler](07-out-of-tree-compilers/extend-another-oot-compiler.md)
- [Check and run an OOT compiler](07-out-of-tree-compilers/check-and-run-an-oot-compiler.md)

### 08 · [Compiler optimizations](08-compiler-optimizations/README.md)

- [Count the transfers of a dispatch](08-compiler-optimizations/count-the-transfers-of-a-dispatch.md)
- [Optimize across dispatches](08-compiler-optimizations/optimize-across-dispatches.md)
- [Optimize the commands of one dispatch](08-compiler-optimizations/optimize-the-commands-of-one-dispatch.md)
- [Check the waits of a schedule](08-compiler-optimizations/check-the-waits-of-a-schedule.md)
- [Turn measurements into a compiler rule](08-compiler-optimizations/turn-measurements-into-a-compiler-rule.md)
- [Library of reusable compiler parts](08-compiler-optimizations/library-of-reusable-compiler-parts.md)
- [Model of device storage and instructions](08-compiler-optimizations/model-of-device-storage-and-instructions.md)

### 09 · [Common compute abstraction (CCA)](09-common-compute-abstraction/README.md)

- [Inspect a schedule before code generation](09-common-compute-abstraction/inspect-a-schedule-before-code-generation.md)
- [Compare a binary with expert code](09-common-compute-abstraction/compare-a-binary-with-expert-code.md)
- [Inspect the commands of a sequencer](09-common-compute-abstraction/inspect-the-commands-of-a-sequencer.md)
- [Close a gap to expert code](09-common-compute-abstraction/close-a-gap-to-expert-code.md)
- [Decide when to measure a rewrite](09-common-compute-abstraction/decide-when-to-measure-a-rewrite.md)
- [Measure whether a schedule change pays](09-common-compute-abstraction/measure-whether-a-schedule-change-pays.md)

### 10 · [Run programs](10-run-programs/README.md)

- [Run the phases of a bundle](10-run-programs/run-the-phases-of-a-bundle.md)
- [Carry state between program calls](10-run-programs/carry-state-between-program-calls.md)
- [Compile and link host code](10-run-programs/compile-and-link-host-code.md)
- [Configure the host code build](10-run-programs/configure-the-host-code-build.md)
- [Generate a static C driver](10-run-programs/generate-a-static-c-driver.md)
- [Complete device calls asynchronously](10-run-programs/complete-device-calls-asynchronously.md)
- [Run one binary on several simulators](10-run-programs/run-one-binary-on-several-simulators.md)

## Experiments

### 11 · [Run experiments](11-run-experiments/README.md)

Set up a study:

- [Write and launch a study](11-run-experiments/write-and-launch-a-study.md)
- [Choose a compiler profile](11-run-experiments/choose-a-compiler-profile.md)
- [Configure the grading tiers](11-run-experiments/configure-the-grading-tiers.md)
- [Grade rounds in the background](11-run-experiments/grade-rounds-in-the-background.md)
- [Bound rounds, time and cost](11-run-experiments/bound-rounds-time-and-cost.md)
- [Run a compiler through stages](11-run-experiments/run-a-compiler-through-stages.md)

Work in a team:

- [Derive a team from a design](11-run-experiments/derive-a-team-from-a-design.md)
- [Start tuning before all checks pass](11-run-experiments/start-tuning-before-all-checks-pass.md)
- [Merge parallel compiler changes](11-run-experiments/merge-parallel-compiler-changes.md)
- [Reuse simulations within a run](11-run-experiments/reuse-simulations-within-a-run.md)
- [Check transfer sizes before scoring](11-run-experiments/check-transfer-sizes-before-scoring.md)
- [Compare coordination strategies](11-run-experiments/compare-coordination-strategies.md)

After a run:

- [Triage a failed grade](11-run-experiments/triage-a-failed-grade.md)
- [Read the records of a run](11-run-experiments/read-the-records-of-a-run.md)
- [Follow the authors of a team](11-run-experiments/follow-the-authors-of-a-team.md)
- [Summarize CPU and subprocess time](11-run-experiments/summarize-cpu-and-subprocess-time.md)
- [Export the activity of a grade](11-run-experiments/export-the-activity-of-a-grade.md)
- [Utilization and service limit formulas](11-run-experiments/utilization-and-service-limit-formulas.md)
- [Calibrate service rates from measurements](11-run-experiments/calibrate-service-rates-from-measurements.md)
- [Add a hardware counter trace](11-run-experiments/add-a-hardware-counter-trace.md)
- [Read the results of a study](11-run-experiments/read-the-results-of-a-study.md)

## Reference

[Command reference](commands.md) · [Compiler tests](../tests/README.md)

### 12 · [Output directories and cache](12-output-directories-and-cache/README.md)

- [Cache shared between runs](12-output-directories-and-cache/cache-shared-between-runs.md)
- [CPU slots shared between runs](12-output-directories-and-cache/cpu-slots-shared-between-runs.md)

### 13 · [Environment variables](13-environment-variables/README.md)

- [Variables read from .env files](13-environment-variables/variables-read-from-env-files.md)
- [Variables for output and checkout setup](13-environment-variables/variables-for-output-and-checkout-setup.md)
- [Variables for tools and toolchains](13-environment-variables/variables-for-tools-and-toolchains.md)
- [Variables for simulators](13-environment-variables/variables-for-simulators.md)
- [Variables for caches and parallel runs](13-environment-variables/variables-for-caches-and-parallel-runs.md)
- [Variables for study inputs](13-environment-variables/variables-for-study-inputs.md)
- [Variables set for child processes](13-environment-variables/variables-set-for-child-processes.md)
- [Variables of the tutorial notebooks](13-environment-variables/variables-of-the-tutorial-notebooks.md)
- [Variables for undistributed test inputs](13-environment-variables/variables-for-undistributed-test-inputs.md)
- [Variables internal to the test suite](13-environment-variables/variables-internal-to-the-test-suite.md)

### [Vector figures](figures/README.md)

## Glossary

The guides use bold terms to connect an idea to the code that implements it. On the documentation site, the same ideas also have a consistent highlight color. For example, `--design` tells Merlin which hardware to model, while `--check each` asks it to verify each transformation.

| Concept | What to look for | Site highlight |
| --- | --- | --- |
| **Data movement** | Which bytes move between the host and the device? | Blue |
| **Storage and reuse** | Which values stay on the device for the next operation? | Sage |
| **Computation** | Which operation transforms the inputs? | Gold |
| **Host work and scheduling** | Who starts a command, and what must finish first? | Gray |
| **Hardware details** | Which instructions, memories and limits does the design declare? | Violet |
| **Checks** | What evidence shows the program produced the expected output? | Rose |

### Terms

| Term | Meaning |
|---|---|
| Design | Merlin's description of one accelerator, in six files |
| Spec directory | The `spec/` directory that holds those files |
| Bundled design | A design under `examples/designs/`, the only kind Merlin executes |
| View | One of five validated records built from the six files |
| Snapshot | A data-only copy of the views |
| System | Instances of designs bound to cores and compilers |
| Mapping | A named equation bound to instructions and storage |
| Indexed equation | The tensor values one instruction produces |
| Engine | In a design, the hardware unit that executes a group of mappings. In the running pages, one simulator build |
| Path | Permission for one engine to read what another wrote |
| Handoff | One value passed along a path, bypassing the host |
| Sequencer | A hardware state machine that issues commands itself. The API and the CCA pages say controller or hardware loop |
| Region | A part of a program that matches a mapping, a candidate until selected |
| Dispatch | A region selected to run on the device |
| Bundle | A captured model as model2MLIR exports it, one program per phase |
| Placed program | Standard MLIR in which the work for an accelerator sits in separate functions |
| Schedule | The order of host steps and dispatches in a program, and of the loads, products, stores and waits inside each dispatch |
| Finding | A difference in uses and transfers that CCA reports between two programs |
| Witness | A concrete input with its expected output |
| Probe | A generated program that exercises one command |
| Capsule | A program with its inputs, results, regions and proofs |
| OOT compiler | The compiler for one design, kept in its own out-of-tree repository |
| Compiler author | Whoever writes the OOT compiler, person or AI agent |
| Study | A YAML file that lists the configurations an experiment compares, its budget and its inputs |
| Experiment level | EL1 to EL4, the set of Merlin tools a compiler author may call |
