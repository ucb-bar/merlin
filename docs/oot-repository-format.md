# Out-of-tree compiler repositories

A Merlin OOT repository implements a compiler for a target. It accepts whole programs and lowers the operations and dependencies in the input IR. The [Gemmini study](../examples/designs/gemmini/experiments/) tests new shapes, offload, and complete captured phases.

## Create a starter

From the Merlin root:

```sh
SPEC=examples/designs/gemmini/spec
OOT=out/scratch/gemmini-compiler

merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed --author-lowering --split-pipeline
merlin oot check "$OOT" --design "$SPEC" --input merlin.placed
```

The generator writes ISA definitions and encoding tests, plus a dialect of tiles where the spec multiplies block-scaled matrices. Implement the conversions and code generation where the scaffold provides entry points. C++ repositories use TableGen, registered passes and CMake. xDSL conversions expose `convert(text)`, with optional object emission through `emit(text, out)`.

The Gemmini study sets `oot.author_lowering` to generate these same empty conversion entry points. Its grader rejects external backend provider bindings and compiles with the candidate's own conversion chain. Without `--author-lowering` the generator also writes the importer of block-scaled tiles.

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

An xDSL entry can declare `derived_from` with `pass`, `module`, and `sha256`
from a current library implementation's `modules_sha256`. Merlin checks the
pin. `declared_derivative` records different entry-point bytes and the author's
lineage claim. `byte_identical` compares the exact files. `repository` leaves
the entry's lineage unspecified. These source identities and reported stages
do not establish numerical equivalence or authorship.

A shared-host placed compiler can return a grouped call in `compile.json`.
Each entry in `dispatch_groups` names consecutive placed dispatch indices and
one defined LLVM symbol. Indices follow lexical order across the entry and its
structured regions. A group's members share one block. `program_bindings`
maps remaining singleton indices to symbols, and `dispatch_lowerings` records
the specialized singletons. Merlin
reconstructs the host graph from the placed input and selected design, checks
coverage and device ABI, and records private and exported SSA values in
`program-schedule-lowering.json`. Grouped compilation assembles that verified
LLVM stage. The receipt establishes routing and ABI. Target command effects
and numerical correctness require execution evidence.

### Prepared artifacts

[Notebook 02](../examples/tutorials/02-experiment-prep.ipynb) generates design-backed repositories for Gemmini, Atlas and MX-Gemmini. After preparation, `merlin oot index-preparation` writes `PREPARED.md` and `experiment/repository-tree.txt`. Keep the run directory together so its relative links resolve.

`merlin oot index-study-tests` links a functional gate, measured performance gate, Lean certificates and native application receipts from `tests/study/`. Operator and layer indexes link the editable PyTorch sources, CPU goldens, and cached interfaces. Native entries identify the compiler input, compiled object and simulator receipt by digest. [Generate the gates](../examples/designs/gemmini/experiments/compiler/grader/README.md)

A reference replay repository can bind an existing target backend through `compiler-provider.json`. Merlin resolves that checkout through `MERLIN_<TARGET>_OOT_SOURCE` or the sibling backend checkout. Keep reference replay artifacts separate from agent inputs and grades.

For Gemmini's raw tile path, validate the compiler output with the selected spec and matching RTL facts. The grader resolves `verification/translation.py` in the maintained backend checkout using `MERLIN_GEMMINI_OOT_SOURCE` or the sibling `gemmini-mlir` repository. The candidate compiler runs separately. Generated scaffolds need no verifier code.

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

`merlin.placed` uses private tensor functions and standard host calls. The definitions carry checked placement attributes. Declare accepted forms in `accepts`. A regular form begins with `dispatch` and lists any features in this order: `batched`, `shared`, `bias`, `relu`, `scale`. An unqualified `dispatch` denotes a two-dimensional signed int8 product with int32 accumulation. A product reaches the compiler whole, whatever its size, and the compiler cuts it into tiles. Only block-scaled matrices come as single tiles (`dispatch_tile`), because each tile carries its own scales. `tile_mappings` lists the supported ones. Without an explicit choice, `merlin oot new` lists `dispatch` for a design that multiplies integers, and `dispatch_operation` with every operation on whole tensors for the others. `dispatch_operation` is a tensor of any shape computed by an operation of the ISA. The manifest lists the supported ones under `isa_operations`, and `matmul` there stands for whole matrix products of small floats. If the attributes of such a function have `program`, the source program scales or rounds a little differently, and the design accepts that. A compiler ignores this attribute, since the body and the other attributes say what to compute. An operation that only moves numbers, such as `transpose` or a load and a store with a pitch (`move_in_then_move_out`), gets one `linalg.transpose`, `tensor.extract_slice` or `tensor.insert_slice` of a matrix. Movements stay on the host for a compiler that does not list one. With `"conversion_scales": true` the listed conversions between float formats also come with a scale, which saves the multiplication or division next to them. Repositories that take `merlin.prepared` declare accepted workload families instead.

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
`raw-le32`, include the word count. A design with instructions of more than 32 bits
uses `raw-le64`: one little-endian word for each instruction, with zeros above it. The driver publishes the files
and builds the receipt with `tools/_image.py`, which needs only the standard
library. The compile context carries the digests of the design and the ISA in
`design_digests`. The backend supplies the encoder and runtime adapter.

Fresh authoring xDSL scaffolds for `merlin.placed` set `host_compilation` to `merlin`. The backend lowers device operations through every target stage. Its final conversion's `host_graph(source, device_llvm)` returns standard MLIR with a tensor-typed `forward` and synchronous calls to device routines. The compile receipt names that file in `host_graph` and can supply a device object in `artifact`. Otherwise Merlin assembles the final device LLVM dialect. Merlin compiles the common host entry, checks the bare-pointer ABI and links the two objects. [Host graph compiler](../src/merlin/runtime/host_calls.py) · [Host lowering pipeline](../src/merlin/infra/mlir.py)

Python clients can read placed MLIR through `PlacedProgram(source, design)`. `dispatch.window()` returns the checked geometry and layout. `dispatch.projections()` returns the ordered operand and result roles and exact readout arithmetic. The sandboxed compiler gets those same facts in `context["dispatches"]`, in entry-block order. The generated xDSL driver can pass the context to `convert_with_context` and `host_graph_with_context`. The backend emits device routines and supplies their symbols. The generated ABI helper links them to the tensor graph.

```python
def host_graph_with_context(source, device_llvm, context):
    module = parse_standard_mlir(source)
    contracts = context["dispatches"]
    symbols = device_symbols_for(module, device_llvm)
    bindings = _host_abi.connect(
        module, contracts, symbols, program_schedule=context["program_schedule"]
    )
    return print_standard_mlir(module), bindings, symbols
```

`parse_standard_mlir`, `device_symbols_for`, and `print_standard_mlir` are backend entry points in this example. The helper creates the synchronous buffer ABI and applies the verified input and output layout adapters. The third return value requests full-program binding verification. Merlin rebuilds the host graph from placed MLIR and those symbols, compares the ordered SSA edges, and writes `program-schedule-lowering.json`. Backends with custom host ABI adapters can return the host graph and specialized bindings. The backend defines the device routines, pass pipeline, and scheduling policy. [Placed program API](../src/merlin/oot/placement.py) · [Host ABI helper](../src/merlin/runtime/device_calls.py) · [Executable check](../tests/unit/oot/test_dispatch_lowering.py)

A compiler with checked per-dispatch local schedules can add `input_sha256` and
`command_scf` to the compile receipt. Each row identifies a lexical placed
dispatch, the digest of its private function and its emitted routine. The
`ports` permutation maps each command-plan tensor argument to an original
operand or result in bare-pointer ABI order. `plan` and `ir` contain relative
`path` and `sha256` fields for the counted plan and the SCF module consumed
by the emitter. Merlin verifies the binding, tensors and access, parses the
saved SCF, and rematerializes it from the plan before writing
`command-scf-lowering.json`. The report also hashes the produced device
artifact. Inspect the local dependencies with
`merlin schedule commands DIR/command-scf/0/commands.mlir --effects`.
This receipt establishes the local control and plan relationship. Actual
command execution and numerical correctness are checked through runtime grading.

Recipe admission accepts whole contracts keyed by design and recipe digest, or the supported fields of `merlin.oot.quantization`. A recipe controls numerical behavior before placement. The [TorchAO notebook](../examples/tutorials/01a-nums-to-torchao.ipynb) shows how the authored rules reach the framework quantizer. [Manifest parser](../src/merlin/oot/repository/manifest.py) · [Hook validation](../src/merlin/oot/repository/hooks.py)

## Check and execute

| Command | Evidence |
| --- | --- |
| `merlin oot check REPO --design SPEC` | Layout, spec bindings and compiler declarations |
| `merlin oot lower REPO --bundle BUNDLE --design SPEC --out DIR` | Lowering with the repository plan, dispatch admission and independent numerical comparison |
| `merlin oot compile REPO INPUT --out DIR` | Compile receipt and stage chain for supplied IR |
| `merlin oot probe REPO --families matmul,matmul_chain --seed 7` | Compilation of unseen programs through the plan and target stages |
| `merlin oot run REPO --fidelity functional --seed 7` | Execution of a linked harness against independent outputs |
| `merlin oot tiles REPO --fidelity cycle-accurate` | Programs of one to six block-scaled tiles against the design's numerics, their cycles and the utilization of the mesh |
| `merlin oot offload REPO` | Evidence that product results depend on accelerator commands |
| `merlin oot rtl-checks REPO --gate fence_before_return,output_store_coverage` | Trace checks against the design's command and storage rules |
| `merlin oot qualify REPO --bundle BUNDLE --whole-phase` | Whole captured phases against their saved inputs and outputs |
| `merlin oot qualify REPO --bundle BUNDLE --sites all --max-macs 0` | Contraction sites on captured operands |
| `merlin oot sims --target gemmini --check` | Available engines and build pin status |

`probe` and `run` default to the manifest's accepted forms. An explicit `--families` can exercise prepared workload families through the candidate's shared plan. Use `--keep` to retain the upstream interface and its receipts beside the target stage IR. For a compiler with `tile_mappings`, `--through tile` on `compile` checks the generated import of the tiles without physical code generation.

A functional engine checks instruction semantics. A cycle-approximate engine estimates timing. Cycle-accurate RTL and FPGA runs use the selected platform's configuration. Compare versions with the same draws, inputs and engine. See [runtime](runtime.md), [OOT composition](oot-composition.md), and the [agent experiment guide](../src/merlin/agent/README.md).
