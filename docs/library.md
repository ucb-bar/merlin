# Library: prompts, transformations and the scheduling core

`lib/` holds reusable compiler knowledge that is target-agnostic at the level of an architecture class: optimization guidance for agents (`lib/prompts`), global passes (`lib/transformations/global-opt`) and schedule families (`lib/transformations/target`). A design makes it target-specific through its description, its RTL facts and an agent experiment. Mechanisms the library is built on stay in `src/`.

| Directory | Import name | Holds |
| --- | --- | --- |
| `src/merlin/compiler/{pipeline,placement,interface}/` | `merlin.compiler.pipeline` | The phases from a bundle to `merlin_iface`: which library passes a plan may select, placement among legal alternatives, dispatch materialization ([lowering.md](lowering.md)) |
| `src/merlin/compiler/normalize/` | `merlin.compiler.normalize` | The exact rewrites every prepared program receives: canonicalization, CSE through provenance, weight layouts bound at build time, pointwise fusion, dead code |
| [Core discovery](../src/merlin/compiler/discovery/) | `merlin.compiler.discovery` | Match source math to declared mappings, enumerate legal dispatch and rewrite candidates, and supply proof witnesses |
| [Global transformations](../lib/transformations/global-opt/) | `merlin.compiler.global_opt` | Optional rewrites an agent or OOT compiler can apply, including activation layout, padded-dot packing and tile-row packing |
| `lib/transformations/target/<class>/` | `merlin.compiler.target.<class>` | Schedule families for one architecture class, each stating the traits it requires |
| [Agent run prompts](../src/merlin/agent/prompts/) | `merlin.agent.prompts` | Harness rules, roles, review, tool guides and turn templates |
| [Optimization guidance](../lib/prompts/) | `merlin.library` | General compiler methods plus guidance on compute, memory, communication and numerics selected by design traits |
| `src/merlin/compiler/schedule/` | `merlin.compiler.schedule` | Kernel IR, primitives with their obligations, checks, cost, codegen, the machine model and block schedule |
| `src/merlin/compiler/dialects/` | `merlin.compiler.dialects` | The `schedule` and `contract` dialects that record selected decisions and established facts |
| `src/merlin/contracts/hardware/traits.py` | `merlin.contracts.hardware.traits` | The trait vocabulary and its derivation from a design description |
| `src/merlin/contracts/hardware/facts.py` | `merlin.contracts.hardware.facts` | The hardware facts document scheduling contracts resolve `{"fact": [...]}` references in, built from a design description and its `merlin circt` facts, with each value's source |

The compiler transformation packages use symlinks under `src/merlin/compiler/`. Setuptools includes both prompt collections in the Merlin distribution. The agent reads run templates from `merlin.agent.prompts`. Use `merlin.library.load()` for compiler optimization guidance.

The design-independent guides cover how to measure evidence, generalize a compiler, identify bottlenecks and explore schedules. The selector includes these for every design. To provide optimization guidance to an experiment, stage it with the command below and use the experiment’s normal inputs. Task instructions and granted tools continue to determine each role’s run prompt.

```sh
merlin lib prompts examples/designs/atlas/spec --out out/atlas-hardware-guidance
```

## How the pieces interact

```
bundle ─► frontend.prepare ─► normalize (always) ─► plan-selected global_opt passes ─► placement ─► merlin_iface (docs/lowering.md)

examples/designs/<d>/spec ─┬─► contracts.traits.derive ──► Traits ──┬─► prompt selection (agent skills)
                           │                                      └─► which families and passes apply
merlin circt FactSet ──────┴─► compiler.schedule.from_design ──► Machine ──► geometry_from_machine ──► Geometry
                                                                    │
lib/transformations (global_opt, target.<class>) ◄── parameters ────┘
        │ a backend names passes in global-opt/pipeline.json and keeps its selected schedule and knobs
        ▼
schedule decisions ──► schedule dialect ──► kernel IR checks and cost ──► backend emission ──► oot check/probe, verification
```

- **Traits** say which kind of hardware a design is: compute organization (`systolic` with its dataflow, `reduction_tree`, `outer_product`, `vector`, `simt`, `scalar`), storage, host ingress (`rocc`, `mmio_csr`, `kernel_launch`), data movement and coherence, issue and hazard handling, and native numerics. Each present trait records the declaration it came from. An axis the description does not determine is reported in `unknown` with the reason.
- **Machine** is the schedule core's model of units, memories, synchronization, the array edge and the instructions the RTL decodes. `from_design(design, facts, commands)` builds it from the software view and checks it against RTL facts wherever both speak. `facts` is a `FactSet` or a `merlin circt` output directory (`load_facts`), and `merlin design inspect SPEC --facts DIR` prints the checked machine.
  - A declared memory joins the one authored RTL memory of equal capacity. An RTL word is what one write addresses, so memories written together at one address are one word. When one RTL word is one declared row, the word fixes the row's element width and the RTL arrays are the banks: a declared bank count must match, and an undeclared one is taken from the RTL. When a row spans several words, the facts do not say which arrays it spans.
  - The square stationary tile must be the edge of a square two-dimensional RTL compute array when one exists. Other shapes are recorded, not compared.
  - With a command binding (`cca.json`; the CLI uses the one beside the spec), each instruction joins the RTL command with the same mask and match, as in `merlin cca`. `Machine.decodes` answers whether the RTL accepts an instruction, and an instruction a mapping, readout or wait names must be decoded.

  - A design's ISA may forbid instructions to every compiler (`compiler_use` on an `isa.py` row, `merlin.contracts.isa.policy`; Gemmini forbids its hardware loops, MX-Gemmini allows them). `from_design` refuses a design whose mapping, readout or wait names one, and the machine carries them in `forbidden`: `check_forbidden(kernel, machine)` reports a call of one, an `InstructionSet` built with them refuses it in `check_kernel` and `emit_c_function`, and `merlin lower` refuses a dispatch whose mapping or exit issues one.

  A disagreement raises `GeometryDisagreement` (`DecodeDisagreement` for instructions) with both values and their sources, agreement is recorded in `provenance`, and a quantity neither source decides is an `Unknown`, never a default. Unit roles and queue depths are not derived: the facts find controllers and queues only by module names.
- **Geometry** is the lossy projection the block schedule addresses. It refuses a machine without a square array edge or without an addressable accumulator store.
- The library selects hardware guides from the design traits. The experiment controls which selected materials the agent receives. A pass reads its hardware numbers from `Machine` or `Geometry`; a scheduling contract reads them from the hardware facts document (`contracts.hardware_facts`), through `design_scheduling_contracts(design_dir, software, facts_dir=...)`.

## Rules

- The scheduling core, the dialects, the IR helpers and `contracts` (apart from its command line) do not import `merlin.compiler.global_opt` or `merlin.compiler.target`. Tools and backends may.
- Nothing under `lib/`, `compiler/schedule`, `compiler/dialects` or `compiler/ir` names a design or a release workload, or assigns a hardware quantity (array edge, scratchpad or accumulator rows, vector length, warp width) as a literal.
- A family package states its required traits. A design's selected schedule, knobs, instruction encodings and ABI stay in its backend repository.
- Migrated files start with `# Migrated from <donor>: <path>`. `docs/library-sources.json` records the donor path and its SHA-256 for every migrated file and test.

`tests/unit/compiler/test_library_layout.py` checks these rules.

## Where the scheduling abstraction went

The donors held three layers that are not converted into one another.

| Donor layer | Destination | Status |
| --- | --- | --- |
| Kernel IR `mk`: records, primitives with obligations, checks, cost, codegen, reroll, `Machine` (merlin-refactored `compiler/kernel_ir`, merlin-full-model `sched/`) | `src/merlin/compiler/schedule/kernel_ir` | Migrated. The derivation from target registries and address-space records is replaced by `schedule.derive.from_design` |
| Counted-loop transforms (`schedule/loops/counted_loops`) | `src/merlin/compiler/schedule/kernel_ir/counted_loops.py` | Migrated. Its LLVM emission path needs the host builder, which is not migrated |
| Block schedule (`schedule/nests`, `schedule/blocks`) | `src/merlin/compiler/schedule/{nests,blocks}.py` | Migrated. These modules still import nothing from Merlin |
| `schedule` and `contract` dialects | `src/merlin/compiler/dialects` | Migrated. The `interface` dialect needs the logical ABI and is not migrated |
| Block and command-stream families: dense, panels (including `dense_panel_epochs`), shared operands, spatial, parts of convolution and elementwise | `lib/transformations/target/systolic` (47 modules) | Migrated with their full-model tests |
| Shared family support: loops (`scf_commands`, completion events, configuration), storage (spills, temporaries), pipeline contracts and stages, the library roster, device shims | `lib/transformations/target/common` (20 modules) | Migrated |
| Remaining families: row softmax, pointwise sources, max stripes, buffer pipelines, configuration loops and contexts, convolution input residency | `lib/transformations/target/{systolic,common}` | Not migrated; the tests that need them are listed in `tests/unit/compiler/target/unmigrated.json` |
| Host vector blocking (`optimizations/*`, the RVV transform schedule) | `lib/transformations/target/vector` | Not migrated |
| Global passes (`transforms`, `quantization`, `partition`, `planning`, `selection`, `lower/options`, `lower/host`, `lower/quant`) | `src/merlin/compiler/normalize`, `lib/transformations/global-opt` | Sorted pass by pass; see "Global passes: enforced, selectable, or the producer's" below |

The families are migrated one at a time, with their ported tests: their function-level imports reach the donors' target registries, runtime backends and simulators, which this branch replaces with design descriptions and `merlin circt`. The families are restricted to their architecture class. The systolic block schedule requires a square array fed by a row-addressed operand store and an addressable accumulator store.

Support the families import came along into `src/`: semantic allocation and rule models (`compiler/semantic`), host lowering helpers for dense sources, borrowed buffers and requantized readouts (`compiler/lower`), the MLIR query surface and change certificates (`compiler/ir`), the donor's instruction-spec resolver (`compiler/hardware/isa`, which now only follows references: the numbers come from `contracts.hardware_facts`, which replaces the donor's introspection facts with the design's views and the `merlin circt` FactSet, cross-checks the two and leaves a quantity neither establishes absent), and the `runtime` dialect.

Adaptations to donor behavior:

- The library roster that every scheduling call hashes for its source identity (`target/common/library_sources.py`) lists only migrated modules and `contracts.hardware_facts`, which scheduling contracts resolve hardware references through, so source digests differ from donor receipts.
- One core-to-library import remains: decoding a v2 change certificate needs the witness types of `global_opt.transforms.structural_rewrites`. The layout test lists it explicitly.

Known gaps carried over from the donors: several `schedule` dialect ops have no executable consumer, some op fields are free-form strings, and there is no adapter to the upstream Transform dialect.

## Global passes: enforced, selectable, or the producer's

A pass's place follows from what it may change:

- **Numerics belong to the producer.** Quantization scope and placement, weight quantization and integer approximations of nonlinear functions decide what the program computes. model2MLIR applies them from a recipe and records them in the bundle. Merlin admits or refuses them and offers no pass that changes them.
- **Exact cleanup is enforced.** A rewrite that changes no value and that no target would decline runs on every prepared program (`merlin.compiler.normalize`, `merlin lib normalize BUNDLE --check`). Neither an agent nor a backend switches it off.
- **Performance choices are selectable.** A rewrite that is exact but pays only on some targets, or whose knobs depend on target facts, is a library pass in `global_opt` or `target.<class>`. An agent or a backend's `pipeline.json` selects it.

Normalization runs these, in order: identity reshape and whole-slice folding, CSE that ignores `prov.*`, binding each stored weight's transpose into its argument (the layout is recorded and applied when weights are bound), fusion of a pointwise producer into its only pointwise consumer, CSE again, and removal of unread values. It never fuses or merges an op marked `prov.int8_conversion` or the single-use pointwise chain leaving a contraction, which a target may absorb into its readout. On full-depth model2MLIR captures (not tracked) every output and every int8 conversion a result depends on stays bit-identical under the independent interpreter, and Gemmini's contraction discovery finds a region for every remaining contraction:

| Program | Merged | Weight layouts | Fused | Text | Discovered regions |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 int8 forward | 1188 | 54 | 16 | 1.5 MB -> 1.0 MB | 54 -> 54 |
| TinyLlama fp32 prefill | 2421 | 155 | 113 | 2.4 MB -> 1.5 MB | 0 -> 0 |
| TinyLlama fp32 decode | 2591 | 155 | 114 | 2.6 MB -> 1.6 MB | 0 -> 0 |
| TinyLlama int8 prefill | 20665 | 155 | 443 | 20.0 MB -> 12.4 MB | 3675 -> 3675 |
| TinyLlama int8 decode | 20836 | 155 | 444 | 20.1 MB -> 12.4 MB | 3675 -> 3675 |
| SmolVLA fp32 prefix_encode | 3559 | 181 | 181 | 4.0 MB -> 2.1 MB | 0 -> 0 |
| SmolVLA fp32 flow_denoise | 2180 | 116 | 130 | 2.3 MB -> 1.2 MB | 0 -> 0 |
| SmolVLA int8 prefix_encode | 23180 | 182 | 821 | 22.8 MB -> 12.4 MB | 3259 -> 3134 |
| SmolVLA int8 flow_denoise | 14637 | 116 | 471 | 12.8 MB -> 7.2 MB | 2036 -> 2036 |

In SmolVLA int8 prefix_encode, CSE merges 125 integer contractions that repeat identical work, so discovery finds one region fewer for each. 1907 of its prepared operations reach no result, among them the recorded conversions 328-338; they are removed and reported, and every conversion a result depends on is compared. Normalization takes 2-5 s for the fp32 programs and 20-38 s for the int8 programs on one thread of this machine. The fp32 programs bind no contraction regions because the Gemmini description admits only int8 contractions.

Where each donor pass went, and the evidence (site counts are from these bundles):

| Donor passes | Decision | Evidence |
| --- | --- | --- |
| `prov_cse`, `tensor_provenance_cse` | Enforced: `eliminate-common` | Every op carries its own provenance, so identical work never merged; thousands of merges per program |
| `weight_prepack`, `transpose_fuse` | Enforced: `bind-weight-layouts` | Every weight reaches its contraction through a transpose of a stored argument (54/54 ResNet-50, 155/155 TinyLlama, 116/116 SmolVLA flow_denoise). The donor passes keyed on `prov.transposed_b`, which model2MLIR does not emit |
| `host-elementwise-fusion`, `fusion_guard` | Enforced: `fuse-pointwise` | Hundreds of single-use pointwise chains per program. The guard's concern (re-evaluating a producer) cannot arise because only single-use producers are fused. The donor guard injected code into its host runner and does not apply |
| `epilogue_fusion`, `requant_fuse` | Target, fact-gated | Every int8 contraction's requantizing exit is recognized by `merlin.compiler.discovery.discover` when the design's readout admits it. The donor passes keyed on `prov.role`, which model2MLIR does not emit |
| `lower/host/propagation`, `lower/host/layout` | Library: `global_opt.layout` | Exact. On ResNet-50, propagation cancels 56 of 334 activation transposes and the connected island plan removes 41. Neither changes TinyLlama, so whether to run them is a target choice |
| `quantization_scope`, `captured-quantization-scope`, `quant_hoist`, `weight_prequant`, `constant-weight-quantize` | Producer (already done) | Weights arrive quantized as int8 buffers and quantization scope is fixed by the recipe |
| `int-softmax`, `int-gelu`, `int-silu`, `int-rsqrt`, `integer-nonlinear`, `int-softmax-table`, `layer-norm-chunked-sums`, `activation-polynomial*` | Producer, if ever wanted | They change numerics. The bundles keep `exp` and `rsqrt` in float, and model2MLIR's recipes offer none of them |
| `scalar-contraction*`, `scalar-reduction-unroll-*`, `pointwise-*` lanes, `fma-intrinsic`, `roundeven-intrinsic`, `exact-math-inline`, `outline-merge-loops`, `sink-deallocs`, `static-arena`, `automatic-host-*`, `finite-integer-math`, `broadcast-math-hoist`, `adjacent-exp`, `rhs-column`, `contraction-row-slice`, `quantize-round-convert`, `host-bounded-rne`, `im2col` panel packing | Host or systolic target, not migrated | They act on the donor's bufferized host pipeline or inject code into its runner, or need a panel width. They belong to a host-lowering family (`target/vector`, scalar host) or to `target/systolic`, which this branch does not have yet |
| `broadcast_fold`, `named_broadcast_fold` | Dropped | No `linalg.broadcast` appears in any bundle |
| `host_pointwise_fusion`, `source_rewrites/{multioutput,recomputation}` | Dropped | No site: fan-out-2 pointwise producers exist (12 in ResNet-50), but none is adjacent and readable as the donor requires |
| `source_rewrites/{row_normalization,normalization_islands}` | Dropped | The island matcher finds no row normalization in TinyLlama or the fixtures |
| `planning/fusion_admission`, `lower/quant` certificate modules (`affine_*`, `bounded_rne_custody`, `late_quant_rne`, ...) | Dropped | They serve the donor's backend protocol and native custody path. `discover`, `oot qualify` and the independent verifier replace them |

## Checks

```sh
python -m pytest tests/unit/compiler/schedule tests/unit/compiler/normalize tests/unit/compiler/global_opt \
    tests/unit/contracts/test_traits.py tests/unit/compiler/test_library_layout.py
```

`tests/unit/compiler/normalize` checks each rewrite on a small program, bit-exactness on the frontend fixtures, and unchanged contraction discovery. `tests/unit/compiler/global_opt` holds the ported full-model layout tests (`merlin/tests/ir/test_layout_propagation.py`, `test_reduction_layout.py`) and a bit-exactness check of both layout passes.

The ported kernel IR tests (configuration, cost, IR, placement, primitives, reroll, synchronization) and the dialect round trip come from merlin-full-model `merlin/tests/ir`. The machine and trait tests run on the Gemmini, Atlas and MX-Gemmini descriptions. They check the derived values, the refusals and a disagreement with RTL facts.

`tests/unit/compiler/target` holds 61 full-model test modules for the families (merlin-full-model e7df771e8 `merlin/tests/{infra,ir}`), with each imported name resolved to the migrated module that defines it. 990 tests pass and need `z3-solver` (the `test` extra). 63 are strict expected failures, each with its reason in `unmigrated.json`: 49 need unmigrated families or host lowering, 12 read a donor source file under its full-model name, 1 expects full-model refusal wording and 1 selects a retired roster version. A strict expected failure that starts passing fails the run until its entry is removed. Six full-model modules were not ported because they test full-model names the refactored donor removed (`compile_schedule`, `convolution_pass_space`, `geometry_from_address_space`): `test_schedule_pipeline`, `test_scheduling_library_freshness`, `test_tiled_convolution_schedule`, `test_convolution_exploration`, `test_convolution_compute_epochs`, `test_convolution_spatial_output_groups`.

No schedule was executed on a simulator or device.
