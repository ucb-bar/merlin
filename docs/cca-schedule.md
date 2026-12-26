# CCA during compilation

A compiler can project its checked command schedule directly into CCA. Lift an expert executable once and keep the analysis and its digests in an operator-owned [expert catalog](cca.md). For a comparison, the candidate and expert need the same workload, design, hardware effects and RTL facts. A candidate-only inspection also works without a catalog.

## Stop before code generation

For example, with an existing placed dense program in `$INPUT` and RTL facts in `$FACTS`, generate a compiler and inspect its schedule.

```sh
SPEC=examples/designs/gemmini/spec
merlin oot new out/scratch/inspect-oot --target gemmini --flavor xdsl \
    --levels commands,isa --design "$SPEC" --input merlin.placed
merlin oot compile out/scratch/inspect-oot "$INPUT" --out out/scratch/inspect \
    --design "$SPEC" --facts "$FACTS" --through cca
```

Add `--cca-expert-catalog "$CATALOG" --cca-expert-id "$ID"` to compare with a cached expert. Select `--cca-entry` to compare a single dense routine in a program with several dispatches. Use `--no-probes` to skip trial library rewrites. The operator reads the catalog after the compiler process exits. Expert paths are absent from the compiler command.

This stopping point supports newly generated, non-composed xDSL compilers with a shared commands stage and one named routine per placed product. It checks the arithmetic and ABI of the planned dispatches. Later host bindings, physical instructions, data values, runtime branches and timing require their own checks. Dense schedules expose product coordinates and issue dependencies. Whole-program inspection records dispatch order, logical values and lifetimes. Specialized schedules without a product projection retain their declared coverage limits.

For an existing commands file, including one saved by an older driver, skip compilation entirely.

```sh
merlin cca schedule --commands "$COMMANDS" --entry "$ENTRY" \
    --target "$SPEC" --facts "$FACTS" \
    --expert-catalog "$CATALOG" --expert-id "$ID" --out out/scratch/compare
```

## Read the evidence

| Output | Contents |
| --- | --- |
| `schedule.json` | Checked routine and contract, transfers, product traversal, dependence witnesses, optional expert comparison and emission audit |
| `cca.mlir` | Inspectable analysis IR with coverage, layouts, issues, dependencies, product digests and up to eight coordinate witnesses |
| `opportunities.json` | Schedule and CCA hashes, comparison, library probes, proposed changes, static costs, evidence scope and citation |

The OOT command puts these files in the `cca/` directory. The standalone schedule command writes directly to its output directory. The schedule index uses `merlin.cca_schedule_opportunities.v1`. Its citation identifies a schedule inspection. Binary advice and execution qualification have separate schemas.

The product comparison uses the same representation for a plan, lifted compiler code and lifted expert code. It hashes coordinates and extents in coordinate order, then compares the reaching operand loads, resident reuse, preceding partial sum, physical memories and rows. Load numbers are ordinals among operand transfers. Product issue order has its own digest. A different load grouping can change the producer identifiers even if the logical bytes agree. The hashes describe the entire selected product stream. The printed witnesses are bounded examples. The comparison does not establish hardware overlap or numerical equivalence.

## Optional emission audit

Supply `--emitted "$LIFT"` to `merlin cca schedule` to compare a previously compiler-bound lift with the same commands. A schedule or binary digest mismatch, incomplete path, missing product coordinates, or changed dependencies, placement or order fails this audit. Expert differences remain observations. Use `merlin cca lift --shared-only` to exclude design CCA callbacks when qualifying a portable analysis on instruction words or an ELF.

The compiler may issue commands directly from a host instruction stream or publish a separately loaded device image. A native image needs a loader ABI. In a host instruction stream, the address calculations, register allocation and branches remain part of the executable. A flat copy of the loadable bytes needs an entry address, segment addresses and zero-fill information.

## Profitability

A bank change can reduce potential conflicts while increasing scalar code. Static estimates are diagnostics. The weight staging screen withholds a performance recommendation when issue separation is the only evidence. Reconciliation checks the exact proposed IR, emitted mechanism, numerical grade and matched timing domain. A positive cycle delta in either available timing source rejects the change. A modeled improvement alone stays labeled `modeled_gain_only`. A matched RTL gain applies to that invocation.

## Continue a compilation

Use `--with-cca` on a fresh generated commands compiler. Its first invocation stops after scheduling. Merlin checks the placed program, inspects the schedule and passes a digest to the driver to continue from those same bytes. A changed checkpoint fails. The full compilation goes through normal validation. Older drivers can still supply a commands file to `merlin cca schedule`. When no routine is selected, multiple dispatches share a program view. Probes investigate grouping and window transport at this scope. Choose one dense entry for the transformation trials and the expert catalog.

Compilers without the shared commands dialect use the verified placed program before the OOT invocation. To run that analysis independently, use the following command. Repeat `--target` for additional units in the design table.

```sh
merlin cca program --placed "$INPUT" --target "$SPEC" --out "$OUT"
```

An optional `--schedule` must match the placed program, including ordered steps and SSA ports. Branches and loop bodies retain lexical scope. A residency request gives no evidence that physical storage was allocated. Grouping candidates still need backend admission. For direct convolutions, the output includes the input window, numerical readout and checked rolling and grouped schedules where supported. The cache and group deltas concern the transport plan. They do not establish hardware overlap or elapsed cycles.

## Retain and verify the compilation

This example takes a captured two-layer INT8 bundle with a program named `forward`. Set `BUNDLE` to its directory, `FACTS` to the matching CIRCT facts directory and `OUT` to a fresh run directory. The last two commands require the declared RV64 simulator and toolchain.

```sh
SPEC=examples/designs/gemmini/spec
R="$OUT/compiler"
L="$OUT/lowered/forward"
S="$BUNDLE/programs/forward"
V="$OUT/verified/scheduled"
merlin oot new "$R" --target gemmini --flavor xdsl --levels commands,isa \
    --design "$SPEC" --input merlin.placed
merlin oot lower "$R" --design "$SPEC" --bundle "$BUNDLE" --keep-stages --out "$OUT/lowered"
merlin oot compile "$R" "$L/interface.mlir" --context "$L/context.json" \
    --design "$SPEC" --facts "$FACTS" --with-cca --out "$OUT/build" \
    --source "$S" --lower "$L" --artifacts "$OUT/inspection"
merlin oot check-interfaces "$R" "$BUNDLE" --program forward \
    --variant scheduled "$L/interface.mlir" --mode rv64 --engine spike-timing \
    --exact-float --design "$SPEC" --out "$OUT/verified"
merlin oot artifacts --build "$V/compile" --source "$S" --lower "$L" \
    --cca "$OUT/build/cca" --elf "$V/forward.elf" --numerical "$OUT/verified/verification.json" \
    --timing "$V/spike-timing.json" --out "$OUT/compilation"
```

The verification harness compiles independently. It reproduces the captured weight permutations before passing inputs to the compiled signature. The exported receipt binds that run's ELF, interface, compile record and stage digests. The additional CCA view must match the placed and command digests in the verified build. This checks artifact identity and numerical outputs. Use the optional emission audit to check individual command operands.

## Reading the tree

`manifest.json` indexes each file by relative path and SHA-256. Source copies with `digest_checked` have been matched to an additional digest at export. Unavailable stages have no retained files. The exporter reads only explicit directories, refuses path escapes and publishes to a fresh destination. Records should come from a trusted evaluator. Hashes identify contents and cannot authenticate a publisher.

| Directories | Contents |
|---|---|
| 00-source, 01-fx, 02-quantization | Native captures, FX and deployed graphs, annotations and recipe when retained |
| 03-model2mlir, 04-global | Input MLIR, normalized program, global pass snapshots and cleanup |
| 05-dispatch, 06-target | Outlined calls, placement, host graph, target stages and compile record |
| 07-scheduling, 08-commands | Program schedule, transformations, before and after IR, checked commands |
| 09-cca, 10-isa | Declared CCA, opportunity evidence and generated ISA |
| 11-emission | Linked program or device image, ABI, optional scalar lowering and disassembly |
| 12-verification | Execution records and reconciliation scoped to the supplied evidence |

On a commands-first backend `06-target/target.mlir` is the input to the first recorded command pass. The final command IR is in stage 08. A compile without linking can end at an object or scalar LLVM IR. The exporter never labels a relocatable object as an executable.

`11-emission/program.json` selects the execution domain. Device images keep their original code bytes, format and ABI, checked against the supplied design. The host path supports static, little-endian, identity-mapped ELF32 and ELF64. To load a flat image, copy only the initialized segment slices listed in `load-map.json`, zero each indicated tail and start at the entry address. Gaps are padding. `program.asm` is disassembly. Host-issued accelerator operations use the generated ISA encoder before scalar lowering. The R-type bridge accepts two declared read ports and preserves issue order through side-effecting inline assembly.

The dense trial list uses Pareto layers over static issue sites, dynamic issues, configuration, waits, rows touched, reads, bytes and the pre-compute prefix. A proposal precedes another if it is no worse on every cost and strictly better on at least one. Rows touched measure address coverage, not peak simultaneous occupancy. These are priorities for measurement, with no predicted speedup. Empty layers mean no eligible checked change demonstrated the requested effect.

## Run a flat host program

For the RV64 example above, copy just `program.json`, `program.bin`, `abi.json` and `load-map.json` from stage 11 to a fresh directory. A current export records the two HTIF mailbox addresses from the linked program. A stripped binary without those symbols cannot use this runner.

```sh
mkdir "$OUT/flat-input"
cp "$OUT/compilation/11-emission"/{program.json,program.bin,abi.json,load-map.json} "$OUT/flat-input/"
merlin runtime run-flat "$OUT/flat-input" --target gemmini --out "$OUT/flat"
```

The runner checks the hashes, segment bounds, entry and mailbox locations. Supply a trusted `--sha256` of the manifest to pin the input. Spike loads the program bytes via `--kernel`. Its generated `htif.elf` contains reset metadata and symbols with zero loadable segments. This path requires a single RAM region and a self-checking host program. The replay reports functional status only. For independently loaded accelerator images use the loader declared by the design.

## Inspect a hardware loop

Use the same pinned FIRRTL source that produced the hardware facts. The design's `config.py` identifies controller modules, reset and ready/valid port names, the selector slice and payload wires. The shared decoder applies the ISA binding to the resulting stream. No controller algorithm or per-kernel command counts are supplied by this wiring.

```sh
"$MERLIN_RISCV64_UNKNOWN_ELF_GCC" -nostdlib -nostartfiles -Wl,-e,kernel \
    tests/fixtures/cca/gemmini/matrix.S -o "$OUT/matrix.elf"
merlin circt controller --module LoopMatmul --entry kernel --target examples/designs/gemmini/spec \
    --facts "$MERLIN_GEMMINI_FACTS" --fir "$MERLIN_GEMMINI_FIR" --elf "$OUT/matrix.elf" \
    --out "$OUT/controller" --firtool "$MERLIN_FIRTOOL" --verilator "$MERLIN_VERILATOR"
```

Repeat with `conv.S`, `LoopConv` and a fresh output directory. Compare the host lift in `lifted.json` with the raw output in `output.json`, the decoded operations and storage history in `controller.json`, and the issue and dependency witnesses in `cca.mlir`. The default controller harness accepts outputs on every tick and supplies no downstream completions. It refuses unresolved inputs, ambiguous selectors, unexpanded commands and streams that fail to drain within `--cycles`. Its ticks describe this harness alone. For a longer reduction, assemble [long.S](../tests/fixtures/cca/gemmini/long.S) and repeat the command with `--service-period 4`. Each service tick returns at most one completion per nonempty queue, using the declared occupancy counters. Drain requires all modeled queues to empty. The receipt records each completion and its supporting occupancy. This is a model of the downstream engine.

Repeat with `--ready-period 2` to admit output on alternate ticks. Compare `stream.multiset_sha256` and `stream.order_sha256`. These hashes include selector, operands and multiplicity and exclude tick numbers. Equal contents with different ordering indicate that the harness conditions affect arbitration. Preserve the service and readiness assumptions with any scheduling claim. An [independent example](../tests/fixtures/cca/walker.fir) exercises variable lengths, zero trips and address wraparound. This harness supports single-clock ready/valid streams with a selector and bounded payloads. It cannot establish physical overlap, data-dependent completions or arbitrary synchronization.

## Check a convolution before emission

With a placed direct convolution, inspect `dispatches[].contract`, `tensor_roles` and `selected` in the checked program schedule. The `cca.command_stream` operation carries an ordered digest of selected commands and concrete operands. A narrowing readout with a zero seed can have a checked native command route even when `windows[].rolling_readout.status` is `refused`. Respect each route's own admission check. The [small regression](../tests/integration/tools/cca/test_kernels.py) compiles a bias-free window, lifts the object independently and reconciles the two records.

## Compare measured changes

Given two retained public command grades, screen the exact library rewrite on the whole panel. Each arm needs the original grade, artifacts, executed schedule and timing evidence at their recorded paths.

```sh
merlin cca screen-panel --before "$BEFORE" --after "$AFTER" --target "$SPEC" \
    --transformation dense.stage_weights --out "$OUT/modeled.json"
merlin cca screen-panel --before "$BEFORE" --after "$AFTER" --target "$SPEC" \
    --transformation dense.stage_weights --rtl-index "$INDEX" --out "$OUT/checked.json"
```

The index maps every case name to a pair such as `{"before":"a/elf-replay.json","after":"b/elf-replay.json"}`. The panel must use a single pinned RTL build. A trial requires changed commands and a strictly shorter modeled call. The second command checks the same decision against RTL, including the cases the screen would have skipped. The screened geometric mean uses a ratio of one for each skipped case. This is a measurement-assisted decision and costs two modeled runs per case. A win does not authorize applying the same change to another shape.

For paired convolution, use the evaluator's directory containing the placed interface, capture, harness and both rolling builds.

```sh
merlin cca rolling --root "$PAIR" --target "$SPEC" --facts "$FACTS" \
    --before-rtl "$ROLLING_REPLAY" --after-rtl "$GROUPED_REPLAY" --out "$OUT/windows"
```

The transport proposal checks indexing, staged rows and logical storage. Check `rolling_readout` separately. The current rolling routes support raw output without bias, or biased narrowing at unit scale without ReLU. The pair checks the emitted group size, physical cache, fences, compute counts, harness and timing for the same capture. Omitting both RTL arguments leaves only modeled timing.

Automatic feedback requires one designated expert, retained public measurements and a qualified command-verified dense or direct-convolution objective. Explicit opt-outs still apply. The broker skips previously reviewed schedules, pauses after a negative probe until the schedule changes and stops on a matched call with no gain against its first measurement. It budgets three diagnoses and checks a 45-second cumulative soft limit before starting another review. Manual inspection remains available.

## Qualify a static trial recommendation

Supply `--facts "$FACTS"` to each `screen-panel` invocation above to retain the
static command features and pin the transformation and checker sources. Use
complete panels from the same design, transform, timing scope and engine. Put
each ordered tensor shape in exactly one split. Each split needs five or more
changed single-product schedules. Identical command IR remains in the panel as
a control and contributes no training signal.

```sh
merlin cca calibrate --train "$TRAIN" --validate "$VALIDATE" --out "$OUT/model.json"
merlin cca schedule --commands "$COMMANDS" --entry "$ENTRY" --target "$SPEC" \
    --facts "$FACTS" --calibration "$OUT/model.json" --out "$OUT/new-shape"
```

Use `--rtl` on calibration only with paired RTL receipts on both panels. The
estimator uses the median log speedup of five nearby training workloads. Features
describe command density, configuration, waits, transfers, prefix, storage,
reuse and partial tiles before and after a checked rewrite. The margin is the
largest leave-one-out training error. The model must beat predicting no change
on mean absolute log error, select at least three validation cases, and select
no ties or losses. Keep the validation panel frozen. A small validation set
cannot guarantee generalization.

Inspect `probes[].static_forecast` in `opportunities.json`. A trial requires an
eligible checked effect, matching sources, a fresh shape, features in range
and estimated gain above the margin. The model cannot override a rejection.
Timing remains unmeasured until paired execution. Calibration artifacts are
operator inputs. A digest detects changes but does not authenticate their author.
