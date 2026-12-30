# Prompts

Optimization guidance for compiler-author agents, written per architecture class rather than per design. `merlin lib prompts SPEC` derives the design's traits (`merlin.contracts.hardware.traits`) and selects every prompt whose `requires` traits are all present and, when `any` is non-empty, at least one of whose `any` traits is present.

| Directory | Guidance on |
| --- | --- |
| `compute/` | How work is computed: systolic dataflows, reduction trees, outer products, vector units, SIMT, the scalar host |
| `memory/` | Software-managed operand and accumulator stores, banks, register files and caches |
| `communication/` | How the host reaches the device: custom instructions, MMIO doorbells, DMA, coherence, queues and fences, kernel launch |
| `numerics/` | Integer accumulation and requantization, mixed-precision floating point, block-scaled formats |
| `method/` | Finding the bottleneck, exploring schedules, what counts as evidence, generalization |
| `mechanisms/` | Optimization mechanisms by facet, with `catalog.json` listing their trait requirements and the library entries (`lib/transformations/catalog.json`) that implement them |

The agent’s [run templates](../../src/merlin/agent/prompts/) define roles, turns, reviews and granted tools. The optimization guides here can be selected and staged independently for a compiler experiment.

Each file starts with frontmatter whose values are JSON:

```
---
id: compute/systolic
title: Systolic arrays
requires: ["systolic"]
any: []
facts: ["Machine.array_edge", "Machine.memories[].rows"]
sources: ["merlin-full-model@e7df771e8: <donor path>"]
---
```

`facts` names the `Machine` or design fields the guidance reads. Guidance never names a design, product or workload and never states a hardware size; it says how to derive sizes from the facts.
