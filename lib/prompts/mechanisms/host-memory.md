---
id: mechanisms/host-memory
title: Host memory mechanisms
requires: []
any: []
facts: []
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/host_memory.md"]
---

# Host memory mechanisms

Applies when generated host code holds large temporaries. Large static stack frames can overflow small host stacks on bare-metal or embedded hosts.

Catalog facet `host_memory`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Stack frame bytes of entry functions against the host stack limit.
- Arena bytes and whether temporaries could share space.

## Mechanisms

### Move oversized static stack temporaries to a module arena (`host_stack_arena`)

- **Does:** Rewrites provable static stack allocations of an entry function into one module-level arena.
- **Applies when:** Allocations are static and the entry function's stack limit is known. Traits: no hardware trait (generic). Program prerequisite: large static temporaries in an entry function.
- **Target supplies:** Host stack limit.
- **Evidence it worked:** Frame and arena bytes before and after, with the program otherwise unchanged.
- **Risks:** Arena size is not runtime peak or cross-layer reuse; reentrancy and concurrency need care.

## Practical notes

- Prefer one arena with lifetime-based offsets over one allocation per temporary.
- Size the arena from the program's static allocations, computed by the compiler, never as a fixed constant.
- Device-visible arenas need the alignment and memory attributes the transfer engine and coherence model require.
- Report arena bytes alongside stack bytes so the change in peak host memory is visible.

## Correctness hazards

- Arenas shared by reentrant or concurrent calls.
- Arena size mistaken for runtime peak memory.

## Anti-patterns

- Raising the stack limit instead of fixing the allocation.
- Hardcoding a stack size in the compiler.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
