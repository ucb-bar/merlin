# Library: prompts, transformations and the scheduling core

`lib/` holds reusable compiler knowledge that is target-agnostic at the level of an architecture class: optimization guidance for agents (`lib/prompts`), global passes (`lib/transformations/global-opt`) and schedule families (`lib/transformations/target`). A design makes it target-specific through its description, its RTL facts and an agent experiment. Mechanisms the library is built on stay in `src/`.

| Directory | Import name | Holds |
| --- | --- | --- |
| `src/merlin/compiler/{pipeline,placement,interface}/` | `merlin.compiler.pipeline` | The phases from a bundle to placed MLIR: which library passes a plan may select, placement among legal alternatives, dispatch materialization ([lowering.md](lowering.md)) |
| `src/merlin/compiler/normalize/` | `merlin.compiler.normalize` | The exact rewrites every prepared program receives: canonicalization, CSE through provenance, weight layouts bound at build time, pointwise fusion, dead code |
| [Core discovery](../src/merlin/compiler/discovery/) | `merlin.compiler.discovery` | Match source math to declared mappings, enumerate legal dispatch and rewrite candidates, and supply proof witnesses |
| [Global transformations](../lib/transformations/global-opt/) | `merlin.compiler.global_opt` | Optional rewrites an agent or OOT compiler can apply, including activation layout, padded-dot packing and tile-row packing |
| `lib/transformations/target/<class>/` | `merlin.compiler.target.<class>` | Schedule families for one architecture class, each stating the traits it requires |
| [Agent run prompts](../src/merlin/agent/prompts/) | `merlin.agent.prompts` | Harness rules, roles, review, tool guides and turn templates |
| [Optimization guidance](../lib/prompts/) | `merlin.library` | General compiler methods plus guidance on compute, memory, communication and numerics selected by design traits |
| `src/merlin/compiler/schedule/` | `merlin.compiler.schedule` | SSA program schedules, partitioned host and device regions, storage lifetimes, and the resource model and checked primitives for target realizations |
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
bundle ─► frontend.prepare ─► normalize (always) ─► plan-selected global_opt passes ─► placement ─► placed MLIR (docs/lowering.md)

examples/designs/<d>/spec ─┬─► contracts.traits.derive ──► Traits ──┬─► prompt selection (agent skills)
                           │                                      └─► which families and passes apply
merlin circt FactSet ──────┴─► compiler.schedule.from_design ──► Machine ──► geometry_from_machine ──► Geometry
                                                                    │
lib/transformations (global_opt, target.<class>) ◄── parameters ────┘
        │ a backend names target passes in dialect/transforms/pipeline.json and records its schedule and knobs
        ▼
schedule decisions ──► schedule dialect ──► kernel IR checks and cost ──► backend emission ──► oot check/probe, verification
```

- **Traits** say which kind of hardware a design is: compute organization (`systolic` with its dataflow, `reduction_tree`, `outer_product`, `vector`, `simt`, `scalar`), storage, host ingress (`rocc`, `mmio_csr`, `kernel_launch`), data movement and coherence, issue and hazard handling, and native numerics. Each present trait records the declaration it came from. An axis the description does not determine is reported in `unknown` with the reason.
- **Machine** is the schedule core's model of units, memories, synchronization, the array edge and the instructions the RTL decodes. `from_design(design, facts, commands)` builds it from the software view and checks it against RTL facts wherever both speak. `facts` is a `FactSet` or a `merlin circt` output directory (`load_facts`), and `merlin design inspect SPEC --facts DIR` prints the checked machine.
  - A declared memory joins the one authored RTL memory of equal capacity. An RTL word is what one write addresses, so memories written together at one address are one word. When one RTL word is one declared row, the word fixes the row's element width and the RTL arrays are the banks: a declared bank count must match, and an undeclared one is taken from the RTL. When a row spans several words, the facts do not say which arrays it spans.
  - The square stationary tile must be the edge of a square two-dimensional RTL compute array when one exists. Other shapes are recorded, not compared.
  - A [target command binding](../src/merlin/contracts/isa/command_binding.py) joins each instruction to the RTL command with the same mask and match. The binding also carries authored effect equations whose storage and operand references are checked against the spec and RTL facts. `Machine.decodes` answers whether the RTL accepts an instruction. Instructions named by a mapping, readout or wait must be decoded. Pass the spec directory or an exported `command-binding.json`. Scheduling loads the contract independently of expert kernel analysis.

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

## Scheduling and pass selection

The `schedule.program` operation binds a complete placed MLIR entry to an ordered sequence of host regions and device calls. Each step preserves its SSA inputs and results, including live fan-out and multiple results. Host regions preserve their internal control flow and effects. Device calls materialize results at the host boundary. A backend may retain storage only with a checked realization. See the [program schedule verifier](../src/merlin/compiler/schedule/program.py) and the [native graph binder](../src/merlin/runtime/device_calls.py).

Use `merlin schedule program PLACED --group-candidates` to inspect connected groups. Use `merlin schedule commands COMMANDS --effects` on the source-bound SCF command IR to verify event edges and show each call's engine and declared backing intervals. SCF owns the loop and its carried values. The target supplies the physical effects and completion behavior. Numerical execution and the command trace establish the behavior of the emitted program.

Add `--physical-storage` with the selected `--design`, `--facts` and `--commands` to check local Stage rows against the bound command effects. The verifier compares read and write intervals derived from constant SSA operands. A constant holding a host register's value is distinct from the register number later chosen by the emitter. The proof reports unknown host configuration and requires separate bank mapping and executed-command evidence. [Executed scheduling examples](../examples/tutorials/05-scheduling-dialect.ipynb)

Use `merlin schedule dma INPUT --out OUT --external-buffers-disjoint --host` to check Affine DMA after upstream lowering to SCF and MemRef. Add `--pipeline` to apply Affine's data-transfer pipeline first. The checker derives byte ranges from static memref shapes and follows each tag through start and wait. It refuses overlapping live accesses, unpaired waits, and operations outside its bounded model. The optional eager host lowering runs validated contiguous copies on the CPU. Accelerator emission requires the target's independent physical storage and completion contract.

The same dialect also expresses resource constraints, tiles and lifetimes inside a selected device step. Merlin derives the machine description from the design and available RTL facts. Each family declares which traits and facts it needs. The backend checks the realization against those facts before it emits commands. See [compiler optimization and qualification](compiler-optimization.md) for checks at the binary and session levels.

Mandatory normalization removes equivalent work and binds stored weights to their expected layout. Optional global passes run in the order selected in the shared plan. Target passes run after conversion to their declared dialect level. Pass records name the scheduled transformations and their options. Keep checks for semantic equivalence separate from profitability measurements.

Run `merlin lib transforms examples/designs/gemmini/spec` to list the selectable
passes, their option types, defaults and minimums, and implementation digests.
It also reports which schedule families the design's declared traits admit.
Individual candidates still need checks for the actual operands, resources and
target implementation. An agent can query the same catalog with the
`transformations_list` action when granted `transformations` separately.

The listing also carries the library catalog
([`lib/transformations/catalog.json`](../lib/transformations/catalog.json)).
Each entry maps an id to the traits it requires, a callable
(`module:function`), the checker that judges its output, a proof status, a
test, and when to use it and what it does. The listing splits the entries into
those that apply to the design and those that do not, each with its reason.
Without `--strategies` the applicable rows are brief (id, family, proof,
callable, when to use it) so the listing stays inside the agent broker's output
cap; naming an entry, global passes included, gives its full record. A
family is refused for missing traits and for its own admission; the systolic
family, for example, refuses designs whose contractions have no signed integer
operand and accumulator formats, and `merlin oot check` reports the same
reason. The mechanisms in `lib/prompts/mechanisms/catalog.json` name the
entries that implement them. `tests/unit/test_library.py` resolves every call
and checker and runs every entry's test.

An entry reaches an author who writes the lowering only when it names a
`transfer` test, which runs it unchanged on more than one design. Under
`compiler_profile: optimized` such an author can read those entries and what
they import. The other entries, the planner and the generated lowering stay
hidden and serve reference builds. A generated `commands` compiler is such a
build: a labelled reference line. Its planner was developed on one design and
on the programs that score that design's studies.

Today 5 of the 31 entries name a `transfer` test, and 22 apply to one design
only. Three of the five remove repeated settings; they share one test, which
runs them on the real load settings of two designs and judges the result
from the designs' descriptions alone. Each architecture class has one design so far, so "general within a
class" is a claim that a second design of the class still has to confirm.

Nine older study files still start their agents from the generated compiler,
with the whole library readable. `SEEDED` in `tests/unit/test_library.py`
lists them, and the list may only shrink. Their numbers measure a change to
that compiler and are not comparable with a compiler an agent builds.

Pass `--strategies NAME` to narrow the answer to a family, a subpackage or
module (`shared_operands`, `shared_rhs`), or one entry by catalog id or
function name; an unknown name is answered with the nearest ones. Each
admission entry point identifies the callable symbol, required arguments,
implementation digest and refusal fallback. The catalog reads the
reviewed module roster and the admission declarations that the compiler uses
at runtime. It describes which inputs to provide. An individual strategy
retires storage, proves equivalence or selects a device command only after its
own checks run on the actual program.

For independent integer projections of the same RHS,
`schedule_dense_shared_rhs_panels` checks storage for a full reduction
over a bounded output-column panel. Its counted IR uses one verified body
for all full panels and a separate tail. A target renderer such as
`emit_c_function` preserves the loop, so increasing the number of panels
increases the dynamic trip count while reusing the same emitted body.
The panel path preserves the full tensor strides and raw accumulator
outputs. It needs separate scaled-readout support to implement a fused
narrowing. On refusal, Gemmini keeps its ordinary shared-RHS tile stream.

[Panel schedule and checks](../lib/transformations/target/systolic/shared_operands/shared_rhs.py) · [Counted-loop C renderer](../src/merlin/compiler/lower/command_c.py)

[Scheduling notebook](../examples/tutorials/05-scheduling-dialect.ipynb) · [Transformation notebook](../examples/tutorials/06-transformations-lib.ipynb) · [Source provenance](library-sources.json)
