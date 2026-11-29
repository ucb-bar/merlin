# Library: prompts, transformations and the scheduling core

`lib/` holds reusable compiler knowledge that is target-agnostic at the level of an architecture class: optimization guidance for agents (`lib/prompts`), global passes (`lib/transformations/global-opt`) and schedule families (`lib/transformations/target`). A design makes it target-specific through its description, its RTL facts and an agent experiment. Mechanisms the library is built on stay in `src/`.

| Directory | Import name | Holds |
| --- | --- | --- |
| `lib/transformations/global-opt/` | `merlin.compiler.global_opt` | Passes over the whole program above a target's dialects: discovery, fusion, layout, quantization placement |
| `lib/transformations/target/<class>/` | `merlin.compiler.target.<class>` | Schedule families for one architecture class, each stating the traits it requires |
| `lib/prompts/` | read as files | Guidance by compute organization, memory, host communication and numerics, selected by traits |
| `src/merlin/compiler/schedule/` | `merlin.compiler.schedule` | Kernel IR, primitives with their obligations, checks, cost, codegen, the machine model and block schedule |
| `src/merlin/compiler/dialects/` | `merlin.compiler.dialects` | The `schedule` and `contract` dialects that record selected decisions and established facts |
| `src/merlin/contracts/traits.py` | `merlin.contracts.traits` | The trait vocabulary and its derivation from a design description |

The import names come from symlinks under `src/merlin/compiler/`, so a source checkout and an installed wheel import the same modules.

## How the pieces interact

```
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
- **Machine** is the schedule core's model of units, memories, synchronization and the array edge. `from_design` builds it from the software view and checks it against RTL storage and compute facts when they are supplied. A disagreement raises `GeometryDisagreement`; an underived quantity is an `Unknown`, never a default.
- **Geometry** is the lossy projection the block schedule addresses. It refuses a machine without a square array edge or without an addressable accumulator store.
- An agent receives the prompts whose required traits the design has, and the passes and families that apply. A pass reads its hardware numbers from `Machine` or `Geometry`.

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
| Block and command-stream families (`schedule/{dense,panels,convolution,spatial,shared_operands,elementwise,loops,storage,pipeline}`) | `lib/transformations/target/{systolic,common}` | Not migrated |
| Host vector blocking (`optimizations/*`, the RVV transform schedule) | `lib/transformations/target/vector` | Not migrated |
| Global passes (`transforms`, `quantization`, `partition`, `planning`, `selection`) | `lib/transformations/global-opt` | Not migrated |

The families are migrated one at a time, with their ported tests: their function-level imports reach the donors' target registries, runtime backends and simulators, which this branch replaces with design descriptions and `merlin circt`. The families are restricted to their architecture class. The systolic block schedule requires a square array fed by a row-addressed operand store and an addressable accumulator store.

Known gaps carried over from the donors: several `schedule` dialect ops have no executable consumer, some op fields are free-form strings, and there is no adapter to the upstream Transform dialect.

## Checks

```sh
python -m pytest tests/unit/compiler/schedule tests/unit/contracts/test_traits.py tests/unit/compiler/test_library_layout.py
```

The ported kernel IR tests (configuration, cost, IR, placement, primitives, reroll, synchronization) and the dialect round trip come from merlin-full-model `merlin/tests/ir`. The machine and trait tests run on the Gemmini, Atlas and MX-Gemmini descriptions. They check the derived values, the refusals and a disagreement with RTL facts. No schedule was executed on a simulator or device.
