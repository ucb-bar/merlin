# Out-of-tree compiler repositories

An out-of-tree (OOT) repository implements a target compiler. Its manifest names the input form, dialects, conversion passes and output ABI. The same compiler must handle new programs and shapes.

## From experiment to publication

```text
spec + workload captures + RTL facts
    │
    ├──► new OOT ──► lowering and passes ──► graded revisions
    │                                            │
    └──► independent tests ──────────────────────┤
                                                 ▼
                                    freeze ──► evaluate ──► publish
```

EL1 starts with a native driver contract. EL2 through EL4 start from generated declarations. Later stages can continue from a promoted commit in that run's `oot.git`. Keep published compilers such as `gemmini-mlir` outside fresh preparation, authoring and grading.

## Create a starter

Run from the Merlin root with a fresh destination.

```sh
SPEC=examples/designs/gemmini/spec
OOT=out/scratch/gemmini-compiler

merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed --author-lowering --split-pipeline
merlin oot check "$OOT" --design "$SPEC" --input merlin.placed
```

Expect `ok` with warnings for unimplemented conversions. This checks the layout. With `--author-lowering`, the author implements each conversion. Omit it to request the spec-derived bound-tile importer where supported. A C++ repository uses TableGen, registered passes and CMake.

## Where to look

| Path | Decision |
| --- | --- |
| `merlin-oot.json` | Accepted forms, dialect chain, driver and ABI |
| `global-opt/quantization/schemes.json` | Numerical recipes the compiler admits |
| `global-opt/pipeline.json` | Ordered passes before placement |
| `global-opt/fusion/policy.json` | Which legal regions to select |
| `global-opt/heuristics/knobs.json` | Parameter domains, defaults and supporting facts |
| `dialect/<level>/` | Operation definitions, semantics and encodings |
| `conversion/<from>_to_<to>/` | Lowering between adjacent levels |
| `dialect/transforms/pipeline.json` | Target passes and their input levels |
| `runtime/` | Host toolchain or device-image adapter |
| `tests/` | Generated dialect and compiler checks |

The split global files replace the combined `global-opt/plan.json` in this example. Choose one complete representation. The [shared pipeline](lowering.md) applies global passes and [placement rules](dispatch-selection.md) before the OOT sees `merlin.placed`.

### Add a target pass

A target pass runs after the conversion that produces its `after` level. Passes on the same level run in list order. For example, add this entry to the target pipeline and put the sequence under `dialect/transforms/passes/`.

```json
{"name": "tile-pointwise", "after": "tile", "transform": "tile_pointwise.mlir"}
```

| xDSL entry | Implementation |
| --- | --- |
| `transform` | Upstream MLIR sequence `@__transform_main` over registered operations |
| `module` | Python `run(text)` or `run_with_context(text, context)` for facts and knob values |
| `library` | Catalog entry operating on program text |

Try a sequence first with `merlin schedule transform PAYLOAD --sequence PASS --out DIR`. On the shared `commands` level, a module can instead return [checked steps](../src/merlin/compiler/schedule/commands/steps.py). For a refused command rewrite, inspect `left_out` in `compile.json` for the routine and reason.

<details>
<summary>Audit an adapted library pass</summary>

An edited module can declare `derived_from` with the catalog `entry`, `module`, `sha256` and `checker`. Merlin checks the source and checker pins. Open `pass-provenance.json` beside `compile.json`.

* `global` records global options, before and after IR hashes and pass decisions. A sibling `lowering.json` must match the input digest.
* `target_reported` records the ordered target stages and xDSL entry-point digests. `byte_identical` checks file equality. `declared_derivative` records the author's lineage claim.
* For MLIR library entries, `pass_ir` names both payloads. Merlin runs its own checker, checks stage continuity and rejects refused rewrites. Read `lib_passes` for an acceptance report or the reason a checker did not run.

A file digest identifies source bytes. Verify the resulting executable separately. [Hook validation](../src/merlin/oot/repository/hooks.py)

</details>

### Prepared artifacts

[Notebook 02](../examples/tutorials/02-experiment-prep.ipynb) prepares the repository. Open `PREPARED.md` or `experiment/repository-tree.txt` after `merlin oot index-preparation`. Keep the output directory together so relative links resolve.

| Evidence | Location |
| --- | --- |
| Design and hardware facts | `spec/`, `rtl/` |
| PyTorch quantizer | `frontend/torchao_quantizer.py` |
| Legal candidates and replay choices | `global-opt/fusion/candidates.{py,json}`, `experiment/dispatch/` |
| Operator lineage | `experiment/dispatch/aten-admission.json`, `tests/aten/cases/` |
| Test sources and links to CPU goldens and cached IR | `tests/index.json`, `tests/{aten,op,kernel,layer,model}/` |
| Grading inputs and evidence | `experiment/study/`, `tests/study/` |
| Pinned lifted code, when supplied | `kernels/` |

Use `merlin oot index-study-tests` to link numerical, timing and proof evidence. Keep authored passes in the compiler and observations under `experiment/`. Runs that grant [CCA](cca.md) check the lifted inputs against their original bytes. A source, spec, input or plan change requires rechecking cached results.

## Compiler input and receipt

The generated [manifest](../src/merlin/oot/repository/manifest.py) selects the compiler command. Its argument list must include `{input}` and `{out}`. Optional fields are `{python}`, `{repo}` and `{context}`. A placed program carries private tensor functions and ordinary host calls. The context gives the chosen recipe, knobs and available dispatches.

`dispatch_region` is a linear tensor region: every output is a weighted sum of inputs plus a constant, and of matrix products of inputs when the row declares `products`. The manifest lists the design rows it takes in `region_mappings`, and Merlin places regions only for listed rows. The compile context names the row, exit, scale and relu, and the function body remains the definition.

```text
merlin.placed ──► tile ──► isa ──┬──► LLVM routines + host calls
                                  └──► device image + ABI
```

For the Gemmini starter, each xDSL conversion implements `convert(text)`. Record relative stage files and pass names in order. Print custom operations in generic MLIR syntax so Merlin can inspect them without importing the candidate.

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

<details>
<summary>Dispatch forms and host fallback</summary>

The manifest's `accepts` lists the supported forms. An unqualified `dispatch` is a 2-D signed i8 product with i32 accumulation, or a product of short floats if the design declares a mapping with its formats. Modifiers appear in order, `batched`, `shared`, `bias`, `relu`, then `scale` or `scales`. One scale applies to all columns. Grouped scales use the declared `scale_columns`. Direct convolution with ReLU or nonunit scaling uses the `scales` form and records the readout.

`dispatch_tile` requires a declared tile mapping. Use `dispatch_elementwise` for declared elementwise mappings. One can hold a plain operation on tensors of any size, such as an addition or `exp`, and the compiler cuts it into tiles of the vector unit. The body has the arithmetic of the program there, as in a product of short floats, and the device may round in other places. The contract of a plain operation has its name, element type, shape, the argument that each operand reads, and the bits of an immediate. The contract of a product of short floats has `transposed` if the second factor arrives by its other axis, as the mapping loads it. The host fallback must preserve arithmetic, layouts and result type. Inspect the selected route and contract digest in `placement.json`. `dispatch_move` requires [marked moves](design-format.md#matrix-units). `merlin.prepared` inputs instead declare workload families. [Placement code](../src/merlin/compiler/placement/__init__.py)

</details>

<details>
<summary>Host calls, grouped dispatches and command schedules</summary>

The `merlin.c` entry `forward` takes pointers to static row-major inputs followed by caller-owned results. Complete device writes before returning. A host-facing backend can supply LLVM dialect IR or an `artifact` naming an object or assembly file.

With `host_compilation: merlin`, define each device function in LLVM dialect and return its exact symbol.

```python
def device_symbols(context):
    return {
        str(row["index"]): f"device_{row['index']}"
        for row in context["dispatches"]
    }
```

Merlin verifies complete coverage, distinct definitions and ABI bindings. It constructs scalar host code, control flow and layout adapters. Inspect `host.graph.mlir`, `program_bindings`, `dispatch_lowerings` and `program-schedule-lowering.json`.

For custom ABIs use `host_graph_with_context(source, device_llvm, context)`. A `dispatch_groups` entry binds consecutive lexical indices in one block to a defined LLVM symbol. Members requiring layout adapters or a residency edge cannot be grouped. The receipt checks routing and observable SSA outputs.

For checked local schedules, add `input_sha256` and `command_scf`. Each entry binds the private function digest, emitted routine, ABI port permutation and hashed plan and IR paths. Merlin reconstructs SCF from `command-plan.txt`. Run `merlin schedule commands DIR/command-scf-lowering.json --receipt --effects` to inspect dependencies. A runtime trace must still confirm the executed commands.

[Host ABI](../src/merlin/runtime/device_calls.py) · [Binding checks](../src/merlin/oot/repository/dispatch_checks.py) · [Placed program API](../src/merlin/oot/placement.py)

</details>

<details>
<summary>Device image output</summary>

For a standalone placed xDSL compiler, set `--output device_image` when creating the starter. The last target conversion implements `emit_image(machine, context)`. Return bytes, an ABI object and format metadata with one `mapping` or an ordered list of distinct `mappings`. Include the word count for `raw-le32`. The generated driver writes the files and their receipt with `tools/_image.py`, which needs only the standard library. The compile context carries the digests of the design and the ISA in `design_digests`.

Merlin supplies the design and ISA digests in the compile context's `design_digests`. The generated `tools/_image.py` uses only the standard library to write a receipt that pins input, design, ISA, image and ABI digests. Both a raw image and a bare-metal ELF can be named `program.bin`. The [runtime adapter](runtime.md#calling-an-oot-device-image-from-mlir) selects the loader by format.

</details>

## Check and execute

Run these checks after implementing the conversions. Use the same inputs, engine and seed when comparing versions.

| `merlin oot` command | Evidence |
| --- | --- |
| `lower REPO --bundle BUNDLE --design SPEC --out DIR` | Placement and numerical comparison |
| `compile REPO INPUT --out DIR` | Stage IR and compiler receipt |
| `probe REPO --seed 7` | Compilation of generated programs |
| `run REPO --fidelity cycle-approx --seed 7` | Numerical replay and estimated cycles |
| `offload REPO` | Output dependence on accelerator computation |
| `rtl-checks REPO --gate fence_before_return,output_store_coverage` | Completion and stores in the command trace |
| `rtl-checks REPO --gate program_result,pass_results` | Whole-program proof and comparisons with successive passes enabled |
| `certify REPO` | Keep proved binaries, retrying with shorter pass prefixes |
| `qualify REPO --bundle BUNDLE --whole-phase` | Captured phases against saved outputs. On functional Spike, also the [order, fence and address rules](../src/merlin/oot/grading/command_rules.py) of the design for the commands that each phase issues |
| `qualify REPO --bundle BUNDLE --whole-phase --limit-code-growth` | Also the size of the code for each accepted form at two tensor sizes |

Inspect `passes.json` for `same`, `unused`, `undecided` or `wrong`. A command trace does not measure RTL cycles. See [runtime](runtime.md), [compiler composition](oot-composition.md) and [experiments](../examples/experiments/README.md).

A simulator that reaches the time limit gives no result. The verdict then marks that check `"passed": null`, counts it in `counts.not_measured` and names it in `not_measured`. It is not a failure, because the simulation may only be slow. It never passes either, because a program that loops forever looks the same. The result is not remembered, so run it again with a longer `--timeout`. A cycle limit, a trap or a crash fails, and so does a compiler that times out.

### Standalone historical replay

For a published compiler, point `OOT` directly at that repository. Translation validation requires an independent evaluator checkout with `verification/translation.py`, selected through `MERLIN_<TARGET>_OOT_SOURCE`. Construction runs cannot import it.

```sh
merlin design export "$SPEC" --out "$SNAPSHOT"
merlin oot compile "$OOT" "$INTERFACE" --out "$BUILD"
merlin oot validate-translation "$INTERFACE" --design "$SPEC" --facts "$FACTS" \
  --commands "$SNAPSHOT/command-binding.json" --build "$BUILD" --out "$VALIDATED" \
  --lean-project "$LEAN_MLIR" --lake "$LAKE"
```

Use the same object named in `validation.json` for native replay. [Proof domain and assumptions](derivation-capsules.md#gemmini-raw-tiles)
