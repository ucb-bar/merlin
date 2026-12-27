# Out-of-tree compiler repositories

A Merlin OOT repository implements a compiler for a target. It accepts whole programs and lowers the operations and dependencies in the input IR. The [Gemmini study](../examples/experiments/) tests new shapes, offload, and complete captured phases.

## From experiment to publication

A fresh construction study generates its own repository from the selected
spec, AOT analyses and test inputs. The agent implements lowering in that
repository. Later stages may continue from the same run's promoted commits.
A publication repository such as `gemmini-mlir` stores successful frozen
compilers. Keep it out of preparation, grading and authoring.

```text
spec + RTL evidence + workload captures
  -> AOT dialects, legal candidates, tests and empty lowering hooks
  -> per-run oot.git -> graded compiler -> freeze -> independent evaluation
  -> publish the selected compiler and its provenance
```

## Create a starter

From the Merlin root:

```sh
SPEC=examples/designs/gemmini/spec
OOT=out/scratch/gemmini-compiler

merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed --author-lowering --split-pipeline
merlin oot check "$OOT" --design "$SPEC" --input merlin.placed
```

The generator writes ISA definitions and encoding tests, plus a virtual tile dialect where the spec defines one. Implement the conversions and code generation where the scaffold provides entry points. C++ repositories use TableGen, registered passes and CMake. xDSL conversions expose `convert(text)`, with optional object emission through `emit(text, out)`.

The Gemmini study sets `oot.author_lowering` to generate these same empty conversion entry points. Its grader rejects external backend provider bindings and compiles with the candidate's own conversion chain. Other consumers can omit `--author-lowering` to generate the spec-derived bound-tile importer.

## Where to look

| Path | Role |
| --- | --- |
| `merlin-oot.json` | Input form, accepted dispatches, dialect levels, conversion chain, build and compile commands |
| `global-opt/pipeline.json` | Ordered shared passes and their options before `merlin.placed` |
| `global-opt/fusion/policy.json` | Reusable fusion and placement policy applied to the resulting IR |
| `global-opt/plan.json` | Combined form used by existing repositories. Select one complete form per repository. |
| `global-opt/fusion/` | Published candidate indexes and placement guidance |
| `global-opt/heuristics/knobs.json` | Knob types, domains, default values and supporting facts |
| `global-opt/quantization/schemes.json` | Admitted numerical recipes |
| `conversion/input_to_<first level>/` | Interface import into the target dialect |
| `dialect/<level>/` | Operation definitions, semantics and encodings |
| `dialect/transforms/{pipeline.json,passes/}` | Target-specific passes and the levels after which they run |
| `conversion/<from>_to_<to>/` | Lowering between levels and into final code |
| `runtime/` | Optional host toolchain profile or device image adapter |
| `tests/` | Dialect, conversion, and functional verification |

Merlin applies the shared plan before invoking a `merlin.placed` study compiler. The design controls placement legality, and the plan picks among legal alternatives. The target pipeline names each pass and its input level in `after`. In the generated xDSL driver, an entry can name a Python `module` exposing `run(text)` or a `transform` file in `dialect/transforms/passes/`. A Transform file defines `@__transform_main` and the driver applies it with stock `mlir-opt` to the preceding stage's payload. Write target operations in generic form when a stage also contains them. Use upstream Transform for rewrites on registered dialects such as Linalg, Tensor and SCF. Use the target passes and Merlin's command checks for physical effects and completion. The driver records pass order and resolved knob values. See [lowering](lowering.md), [dispatch selection](dispatch-selection.md), and [scheduling](../examples/tutorials/05-scheduling-dialect.ipynb).

```json
{"name": "tile-pointwise", "after": "tile", "transform": "tile_pointwise.mlir"}
```

The checked compilation writes `pass-provenance.json` beside `compile.json`.
`global` records unchanged library implementations selected by the shared pipeline,
their options, before and after MLIR digests, and whether each pass applied or declined.
`merlin oot compile` joins a sibling `lowering.json` when its interface digest
matches the compiled input. `target_reported` lists declared passes that the
driver reported in order, with the relative entry-point path and digest for xDSL.
Transform sequences carry `implementation: mlir_transform`.
Use `merlin schedule transform PAYLOAD --sequence PASS --out DIR` to try a
sequence on an actual stage before adding it to the target pipeline. The
trial publishes the rewritten payload and a receipt with input, sequence,
tool and output digests. The scheduling broker exposes this as
`schedule_transform`.
Native sessions retain this link when they rename a phase entry for the host
ABI. The receipt includes both the placed and native input digests.

An xDSL entry can declare `derived_from` with `entry`, `module`, `sha256` and
`checker`: a library catalog entry (a global pass or a family entry from
`merlin lib transforms`), the current digest of the module the copy started
from, and the current digest of the module holding the entry's checker. Merlin
checks both pins. `declared_derivative` records different entry-point bytes and
the author's lineage claim, and `lib_passes` lists each declared copy with its
entry, label, checker and proof status. `byte_identical` compares the exact files. `repository` leaves
the entry's lineage unspecified. These source identities and reported stages
do not establish numerical equivalence or authorship.

Entries with `"interface": "mlir"` in the library catalog go further. The driver
writes the IR on both sides of such a pass and names the files in `pass_ir`.
Merlin then runs its own copy of the entry's checker on them with the design's
facts, and a refusal fails the compile. An edited copy may therefore specialize
how a pass plans, but not what is legal. Merlin also requires the pass's recorded
output to be the stage the compile returned, or the input of the next judged pass.
`lib_passes` holds each `verdict`: `accepted` with the checker's report, or
`not_run` with the reason. Other entries' checkers judge in-process objects, which
a compile does not record. When a copy of such an entry runs at the shared
`commands` level, Merlin instead checks that its schedules still compute their
products on the design; at any other level the verdict is `not_run`, and
`merlin oot rtl-checks --gate pass_results` judges the pass by what the compiled program still computes.
The recorded IR comes from the repository's own driver, so execution grading still
decides whether the final program is right.

A shared-host placed compiler can return a grouped call in `compile.json`.
Each entry in `dispatch_groups` names consecutive placed dispatch indices and
one defined LLVM symbol. Indices follow lexical order across the entry and its
structured regions. A group's members share one block. Members can be bound
tiles, which keep their call operand order, elementwise calls, moves, and dense
products. Members with layout adapters or a residency edge are refused. `program_bindings`
maps remaining singleton indices to symbols, and `dispatch_lowerings` records
the specialized singletons. Merlin
reconstructs the host graph from the placed input and selected design, checks
coverage and device ABI, and records private and exported SSA values in
`program-schedule-lowering.json`. Grouped compilation assembles that verified
LLVM stage. The receipt establishes routing and ABI. Target command effects
and numerical correctness require execution evidence.

### Prepared artifacts

[Notebook 02](../examples/tutorials/02-experiment-prep.ipynb) generates design-backed repositories for Gemmini, Atlas and MX-Gemmini. After preparation, `merlin oot index-preparation` writes `PREPARED.md` and `experiment/repository-tree.txt`. Keep the run directory together so its relative links resolve.

`merlin oot index-study-tests` links a functional gate, measured performance gate, Lean certificates and native application receipts from `tests/study/`. Operator and layer indexes link the editable PyTorch sources, CPU goldens, and cached interfaces. Native entries identify the compiler input, compiled object and simulator receipt by digest. [Generate the gates](../examples/experiments/README.md)

The optional historical raw tile check requires a separate evaluator checkout.
The shared rolling verifier uses `programming.row_transfer` and the declared matrix and readout
bindings. A missing binding fails the physical check. A structural row transport proof alone establishes neither
physical fence counts nor an executed speedup.

### Standalone historical replay

Point `$OOT` directly at the published compiler to reproduce its build.
Merlin rejects compiler redirection through `compiler-provider.json` in all modes.
For standalone validation, set `MERLIN_<TARGET>_OOT_SOURCE` to an independent
checkout containing `verification/translation.py`. Compiler construction cannot
import that verifier.

```sh
merlin oot compile "$OOT" "$INTERFACE" --out "$BUILD"
merlin oot validate-translation "$INTERFACE" --design "$SPEC" --facts "$FACTS" \
  --commands "$CCA_CONFIG" --build "$BUILD" --out "$VALIDATED" \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

`$VALIDATED/validation.json` links the Lean proof, input, tile, ISA, LLVM, and validated `forward.o`. Use this exact object for the native check. [Proof domain and assumptions](derivation-capsules.md#gemmini-raw-tiles)

| Item | Location in the prepared repository |
| --- | --- |
| Spec and extracted hardware facts | `spec/README.md`, `rtl/README.md` |
| TorchAO adapter and recipe admission | `frontend/torchao_quantizer.py`, `global-opt/quantization/schemes.json` |
| Legal regions, covers, residency choices and replay plans | `experiment/dispatch/<catalog>/` and `global-opt/fusion/candidates.{py,json}` |
| ATen lineage and checked operator witnesses | `experiment/dispatch/aten-admission.json`, `tests/aten/`. Runnable PyTorch declarations are under `tests/aten/cases/`. |
| Functional test suite | `tests/index.json` indexes `aten/`, `op/`, `kernel/`, `layer/` and `model/`. Exports, CPU goldens and checked interfaces are linked from the preparation run. |
| Study inputs and configuration | `experiment/study/README.md` |
| Lifted kernels | `kernels/`, populated from pinned lift fixtures when CCA evidence is supplied. The compiler run checks the inventory against its starting bytes. Put author measurements and IR excerpts under `experiment/`. |

Within `op/`, `kernel/`, `layer/` and `model/`, `functional.json` indexes numerical witnesses and `perf.json` indexes recorded measurement evidence. Python numerical cases use the `functional_` prefix. `aten/` keeps a single source-operator index.

Use lifted kernels to inspect machine code and compare schedules. Build the compiler's reusable lowering in the conversion and pass modules. [CCA walkthrough](../examples/tutorials/07-cca.ipynb)

The ATen suite runs each Python declaration and its saved PyTorch export on the CPU. model2MLIR imports the export. Merlin lowers the imported program and keeps `interface.mlir` under the run's `out/` directory. The test index pins that chain and links to its checked cache. Rebuild the corpus after changing the source, inputs, spec, or compilation plan.

## Compiler input and receipt

`merlin.placed` uses private tensor functions and standard host calls. The definitions carry checked placement attributes. Declare accepted forms in `accepts`. A regular form begins with `dispatch` and lists any features in this order: `batched`, `shared`, `bias`, `relu`, then `scale` or `scales`. `scale` multiplies every output column by one factor. `scales` has one factor per group of columns, as many columns as the target stores under one factor (`scale_columns` in the spec's readout binding), and includes `scale`. A direct convolution that applies ReLU or a factor other than one takes the `scales` form; its contract lists them under `readout`. An unqualified `dispatch` denotes a two-dimensional signed int8 product with int32 accumulation. `dispatch_tile` uses a declared `tile_mappings` contract. `dispatch_move` holds static moves of one element type into complete tiles of a declared `move_mappings` row. Merlin offers one only for [moves that the backend marked](design-format.md#shared-design-descriptions). Repositories that take `merlin.prepared` declare accepted workload families instead.

A recipe-bound tile keeps its declared arithmetic, operand layouts and result type on the host and on its pinned device. The shared plan can select `host` for one site or set `placement.bound_tiles` to `host` as a reusable policy. Merlin also considers the verified host body when the backend's `accepts` or `tile_mappings` cannot consume the device form. `placement.json` records the selected route and the same numerical contract digest. [Placement implementation](../src/merlin/compiler/placement/__init__.py)

The grader derives the required readout and residency evidence from the verified computation. Declare supported schedules with `dispatch_schedules`. [Placed MLIR](lowering.md#placed-mlir)

`compiler.compile` is an argv array with `{input}` and `{out}` placeholders. Optional placeholders are `{python}`, `{repo}`, and `{context}`. The context supplies admitted recipe data, knob values, and the available dispatch search. Every conversion advances one level in the declared chain. A compiler using the tile and ISA levels returns a receipt of this shape:

```json
{
  "schema": "merlin.oot.compile",
  "stages": [
    {"level": "tile", "ir": "ir/1-tile.mlir"},
    {"level": "isa", "ir": "ir/2-isa.mlir"},
    {"level": "llvm", "ir": "ir/3-llvm.mlir"}
  ],
  "passes": [
    "convert-input-to-gemmini-tile",
    "lower-gemmini-tile-to-gemmini-isa",
    "convert-gemmini-isa-to-llvm"
  ],
  "abi": "merlin.c"
}
```

Names and order must match the manifest and pipeline. Stage files are relative to the output directory. For interface grading, a host-only input may carry host IR through the target levels. The final stage must still be fully lowered.

Print custom target operations in MLIR's generic form so Merlin can parse them without loading candidate code. Merlin walks the parsed operations to verify the declared dialect stages and inspect device instructions. For upstream custom syntax, Merlin can use the configured `mlir-opt` to print the generic form.

The `merlin.c` entry `forward` takes one pointer per static, row-major argument, then one per caller-owned result. The host-facing compiler may return LLVM-dialect IR or name a relocatable object or assembly file in `artifact`. Complete device writes before returning. A device with its own instruction format can return an image and ABI through the [runtime adapter](runtime.md#calling-an-oot-device-image-from-mlir).

A standalone placed-input compiler can declare `"output": "device_image"` in its manifest. Its IR chain ends at the final target dialect. Its compile receipt names `program.bin`, the encoding format, a separate ABI file, and the digests of the input, design, ISA, image, and ABI. Atlas declares `raw-le32`. The bare-metal session runtime publishes an ELF as `program.bin` and declares the `merlin.c` phase ABI. The filename is shared and the format selects the loader.

For a generated xDSL starter, pass `merlin oot new ... --output device_image` with
placed input, or set `oot.output` to `device_image` in an xDSL experiment. The
last conversion implements `emit_image(machine, context)` and returns bytes,
the ABI object, and metadata containing the encoding format and either one
declared `mapping` or an ordered list of distinct `mappings`. For
`raw-le32`, include the word count. The driver publishes the files
and builds the receipt. The backend supplies the encoder and runtime adapter.

Fresh xDSL scaffolds for `merlin.placed` delegate standard host compilation to Merlin.
The target emits one LLVM function per selected dispatch. In the final conversion,
return the exact symbols defined by that lowering. The following example assumes
the emitter names the functions `device_0`, `device_1`, and so on.

```python
def device_symbols(context):
    return {
        str(row["index"]): f"device_{row['index']}"
        for row in context["dispatches"]
    }
```

The generated driver writes `device_symbols` to the initial compile record.
Merlin checks complete coverage, distinct symbols and definitions in the device IR.
It builds the synchronous host calls in lexical order, including verified layout
adapters for windows and projections. The host compiler owns scalar arithmetic,
SCF regions, tensor buffers and the entry point. After verification, inspect
`host.graph.mlir`, `program_bindings` and `dispatch_lowerings` in `compile.json`,
and the ordered SSA evidence in `program-schedule-lowering.json`.

For custom ABIs or grouped dispatches, replace the symbol hook with
`host_graph_with_context(source, device_llvm, context)` and supply the graph and
bindings directly. A custom graph can also accompany an emitted object.
Python clients can use `PlacedProgram(source, design)` to inspect the geometry,
projection operands and readout arithmetic that the agent sees in the compile context.
[Placed program API](../src/merlin/oot/placement.py) · [Host ABI](../src/merlin/runtime/device_calls.py) · [Binding checks](../src/merlin/oot/repository/dispatch_checks.py)

A compiler with checked per-dispatch local schedules can add `input_sha256` and
`command_scf` to the compile receipt. Each row identifies a lexical placed
dispatch, the digest of its private function and its emitted routine. The
`ports` permutation maps each command-plan tensor argument to an original
operand or result in bare-pointer ABI order. `plan` and `ir` contain relative
`path` and `sha256` fields for the counted plan and the SCF module consumed
by the emitter. Merlin verifies the binding, tensors and access, parses the
saved SCF, and rematerializes it from `command-plan.txt` before writing the
`merlin.oot.command_scf.v2` receipt `command-scf-lowering.json`. The report
also hashes the produced device artifact. Inspect the published dependencies
with `merlin schedule commands DIR/command-scf-lowering.json --receipt --effects`.
This receipt establishes the local control and plan relationship. Actual
command execution and numerical correctness are checked through runtime grading.

Python target passes can define `run(text)`, or `run_with_context(text, context)`
when a rewrite needs declared capabilities or knob values. The contextual
entry point takes precedence. At the shared `commands` level a module can define
`steps(schedule)` instead and return the changes it wants, such as
`[(hoist, Cursor(("m", "n"), 0)), (fuse, Cursor(("m",), 1))]`. Merlin makes each change
that is proved to issue the same commands, up to repeats and the order of
independent ones, and skips the others
([steps](../src/merlin/compiler/schedule/commands/steps.py)). However a pass at this
level is written, a routine that Merlin's checker refuses stays as it was before the
pass. `left_out` in `compile.json` names the pass, the routine and the reason. For example, a transfer rewrite can load the
active spec from `context["designs"][target]` to get the maximum row bytes.
The pass returns rewritten MLIR. The command-stage verifier independently
checks the arithmetic and resource effects of the rewritten schedules. The
same entry points run in generated compilers and in Gemmini's mixed command
pipeline. [Pass invocation](../src/merlin/compiler/lower/target_pass.py)

Recipe admission accepts whole contracts keyed by design and recipe digest, or the supported fields of `merlin.oot.quantization`. A recipe controls numerical behavior before placement. The [TorchAO notebook](../examples/tutorials/01a-nums-to-torchao.ipynb) shows how the authored rules reach the framework quantizer. [Manifest parser](../src/merlin/oot/repository/manifest.py) · [Hook validation](../src/merlin/oot/repository/hooks.py)

## Check and execute

| Command | Evidence |
| --- | --- |
| `merlin oot check REPO --design SPEC` | Layout, spec bindings and compiler declarations |
| `merlin oot lower REPO --bundle BUNDLE --design SPEC --out DIR` | Lowering with the repository plan, dispatch admission and independent numerical comparison |
| `merlin oot compile REPO INPUT --out DIR` | Compile receipt and stage chain for supplied IR |
| `merlin oot probe REPO --families matmul,matmul_chain --seed 7` | Compilation of unseen programs through the plan and target stages |
| `merlin oot run REPO --fidelity functional --seed 7` | Execution of a linked harness against independent outputs |
| `merlin oot offload REPO` | Evidence that product results depend on accelerator commands |
| `merlin oot rtl-checks REPO --gate fence_before_return,output_store_coverage` | Trace checks against the design's command and storage rules |
| `merlin oot rtl-checks REPO --gate transfer_limits,program_result --max-dim 64` | Traced commands stay within the spec's limits, and the binary, host code included, is proved to compute what its source says for every input. Without a proof, the detail gives an input that shows a difference, or why the check could not decide |
| `merlin oot rtl-checks REPO --gate pass_results` | Each pass keeps what the program computes: the compiler is built without its passes, then with one more each time, and the commands of neighbouring builds are compared. This covers passes at every level, including the author's own. `passes.json` lists each as `same`, `unused`, `undecided` or `wrong`, with the command behind a wrong result, and names the passes no program verified. Overwritten inputs, results that no fence waits for, and loads and stores that race in host memory count as wrong too. Products of a few chosen shapes join the drawn programs so that more passes have something to change |
| `merlin oot certify REPO` | Compile programs and keep only binaries that are proved, for every input, to compute what their source says. A binary without a proof is built again without the compiler's last pass, then without the last two, and so on; a program that no version compiles with a proof is refused |
| `merlin oot qualify REPO --bundle BUNDLE --whole-phase` | Whole captured phases against their saved inputs and outputs |
| `merlin oot qualify REPO --bundle BUNDLE --sites all --max-macs 0` | Contraction sites on captured operands |
| `merlin oot sims --target gemmini --check` | Available engines and build pin status |
| `merlin oot spec-test --target gemmini --out DIR` | The spec's description of each command against the design's simulator |

`probe` and `run` default to the manifest's accepted forms. An explicit `--families` can exercise prepared workload families through the candidate's shared plan. Use `--keep` to retain the upstream interface and its receipts beside the target stage IR. Use `--through tile` on `compile` to check the generated virtual tile import without physical code generation.

A functional engine checks instruction semantics. A cycle-approximate engine estimates timing. Cycle-accurate RTL and FPGA runs use the selected platform's configuration. Compare versions with the same draws, inputs and engine. See [runtime](runtime.md), [OOT composition](oot-composition.md), and the [agent experiment guide](../src/merlin/agent/README.md).
