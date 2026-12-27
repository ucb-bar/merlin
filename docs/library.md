# Compiler library

Start with a design and ask which transformations it admits. Run these commands from the repository root.

```sh
spec=examples/designs/gemmini/spec
merlin lib transforms "$spec"
merlin lib transforms "$spec" --strategies systolic
merlin lib prompts examples/designs/atlas/spec --out out/atlas-hardware-guidance
```

The first listing gives pass options, defaults, minimums, implementation digests and family eligibility. Narrow the second by package, module or entry, for example `shared_operands` or `shared_rhs`. Look at the checker and refusal path before choosing a strategy. Staging guidance writes files. The experiment controls which files the author can read.

## How the pieces interact

```text
spec ──→ design traits ──→ eligible guidance and strategies
  │
  └─ + RTL facts ──→ machine ──→ storage and issue constraints
                                          │
program → normalize → optional passes → placement
                                          │
                                schedule and verify
                                          │
                             target emission → replay
```

| Where | What lives there |
|---|---|
| [Harness prompts](../src/merlin/agent/prompts/) | Roles, reviews, tool guides and turn templates. |
| [Optimization guidance](../lib/prompts/) | Methods for measuring, diagnosing and optimizing. `merlin.library.load()` reads these prompts. |
| [Normalization](../src/merlin/compiler/normalize/) | Mandatory cleanup, pointwise fusion, common subexpressions and weight layouts. |
| [Discovery](../src/merlin/compiler/discovery/) | Legal matches and evidence from the actual arithmetic, maps and uses. |
| [Global passes](../lib/transformations/global-opt/) | Optional layout, padded-dot and row-packing rewrites, imported as `merlin.compiler.global_opt`. |
| [Target families](../lib/transformations/target/) | Strategies by architecture class, imported as `merlin.compiler.target`. |
| [Scheduling](../src/merlin/compiler/schedule/) and [dialects](../src/merlin/compiler/dialects/) | SSA dependencies, resources, lifetimes, command effects and checked decisions. |

[Traits](../src/merlin/contracts/hardware/traits.py) describe compute organization, ingress, storage, coherence, issue, hazards and native arithmetic. Every known trait cites a declaration. Missing information stays unknown. A systolic contraction strategy can still refuse a mapping without signed integer inputs and accumulators.

<details>
<summary>How the machine model reconciles spec and RTL</summary>

`merlin design inspect SPEC --facts DIR` calls the [machine builder](../src/merlin/compiler/schedule/derive.py). It accepts a fact set or a CIRCT output directory. The [hardware facts](../src/merlin/contracts/hardware/facts.py) resolve scheduling contract references and preserve their sources.

- **Memory.** Match a unique authored RTL store of equal capacity. If one write addresses exactly one declared row, its width determines the row width and the physical arrays determine the bank count. A row spanning several words leaves the partition unresolved without another declaration.
- **Array.** Compare the stationary tile edge with a square two-dimensional array when available. Record other shapes separately. The block planner requires a square edge and addressable accumulator.
- **Instructions.** The [command binding](../src/merlin/contracts/isa/command_binding.py) matches mask and value, then checks storage and operand references. Use a spec directory or exported `command-binding.json`. Mapping, readout and wait instructions must decode when RTL evidence is supplied.
- **Restrictions.** The [ISA policy](../src/merlin/contracts/isa/policy.py) applies during machine construction, placement, [command checking](../src/merlin/compiler/schedule/commands/verify.py) and [emission](../src/merlin/compiler/lower/command_c.py). A design may expose an instruction for decoding while excluding it from compiler output.

Conflicting values raise `GeometryDisagreement` or `DecodeDisagreement` with both sources. Controller names alone cannot establish queue depth or unit role. Scheduling works independently of expert analysis.

</details>

## Rules

1. Put target declarations in `examples/designs/<design>/spec/` and target implementation in the external backend. Derive hardware quantities from declared facts.
2. A family states required traits. Shared scheduling, dialect, IR and contract code stays independent of optional library passes.
3. Preserve migration notices, donor paths and digests in [the source record](library-sources.json). Check the [layout tests](../tests/unit/compiler/test_library_layout.py).

The [catalog](../lib/transformations/catalog.json) binds each ID to a function, checker, proof status, test and applicability conditions. [Mechanism prompts](../lib/prompts/mechanisms/catalog.json) reference those IDs. The CLI reports applicable and refused entries. An agent with the `transformations` grant can query `transformations_list`.

**Author access is narrower than catalog membership.** In a fresh optimized compiler with author-written lowering, the [source filter](../src/merlin/library.py) exposes entries with a `transfer` test across designs, plus their imports. Check current eligibility directly.

```sh
python - <<'PY'
from merlin import library

print(len(library.offered()), len(library.catalog()))
PY
```

The generated `commands` planner is a reference compiler. Results from tuning that starting point and results from building a compiler from scratch answer different questions. The [study checks](../tests/unit/test_library.py) track which pilots use a generated seed.

## Scheduling and pass selection

Optional passes run in [plan order](lowering.md). Target passes run after conversion to their declared dialect. The [program verifier](../src/merlin/compiler/schedule/program.py) preserves host effects, fan-out and every result. The [native binder](../src/merlin/runtime/device_calls.py) checks ordered calls. Device retention needs a physical lifetime proof.

For independent projections sharing one weight, the [panel strategy](../lib/transformations/target/systolic/shared_operands/shared_rhs.py) keeps a full reduction for a bounded column panel. One counted body handles full panels, then a tail handles the remainder. The C renderer preserves the loop and full tensor strides. Raw accumulator output needs a separate proof before scaled narrowing. If admission fails, the backend can keep its original weight stream.

| Command | Evidence |
|---|---|
| `merlin schedule program PLACED --group-candidates` | Structurally connected groups and live result ports. |
| `merlin schedule commands COMMANDS --effects` | Verified event edges, engines and storage intervals in counted SCF. |
| Add `--physical-storage --design SPEC --facts DIR --commands BINDING` | Check local row ranges derived from constant operands. A host constant differs from its eventual register number. Unknown host configuration, bank mapping and executed transfers still need evidence. |
| `merlin schedule dma INPUT --out OUT --external-buffers-disjoint --host` | Check byte ranges and tagged waits, then lower eligible copies synchronously. Assert disjointness only when known. |

[Command and binary verification](compiler-optimization.md) · [Scheduling examples](../examples/tutorials/05-scheduling-dialect.ipynb) · [Transformation examples](../examples/tutorials/06-transformations-lib.ipynb)
