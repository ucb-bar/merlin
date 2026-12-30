# Optimization guides for compiler authors

Each file in this folder is a guide for an agent that writes a compiler: how to make programs fast on one class of hardware. A guide is written for a class of architecture, never for one design. It names no design, product or workload and states no hardware size. It says how to derive sizes from the facts of the design it is given.

## Select the guides of a design

```console
$ merlin lib prompts SPEC
<design>: explicit_dma, rocc, systolic
+ communication/dma                        requires ['explicit_dma']
+ compute/scalar-host                      applies to every design
+ compute/systolic                         requires ['systolic']
```

`SPEC` is the directory of a design. The first line names the design and lists the traits Merlin derives from it ([traits.py](../../src/merlin/contracts/hardware/traits.py)). The output is shortened to three traits and three guides. A guide is selected when the design has every trait in its `requires` and, if `any` is not empty, at least one trait of `any`. `--all` also lists the guides that do not apply, with the reason. `--out DIR` copies the selected guides into a new directory. A stage of an experiment can give each of its authors a list of guide ids with its `guides` key ([stages.py](../../src/merlin/agent/stages.py)).

## Folders

| Folder | Guides on |
|---|---|
| `compute/` | How work is computed: systolic dataflows, reduction trees, outer products, vector units, SIMT, the scalar host |
| `memory/` | Operand and accumulator stores managed by software, banks, register files and caches |
| `communication/` | How the host reaches the device: custom instructions, MMIO doorbells, DMA, coherence, queues and fences, kernel launch |
| `numerics/` | Integer accumulation and requantization, mixed-precision floating point, block-scaled formats |
| `method/` | Finding the bottleneck, exploring schedules, what counts as evidence, generalization |
| `mechanisms/` | Optimization mechanisms by facet. `catalog.json` lists their trait requirements and the [library entries](../transformations/catalog.json) that implement them |

The prompts that define the roles, turns, reviews and tools of an agent are a separate set, in [src/merlin/agent/prompts/](../../src/merlin/agent/prompts/).

## Frontmatter

Each guide starts with frontmatter whose values are JSON:

```
---
id: compute/systolic
title: Systolic arrays
requires: ["systolic"]
any: []
facts: ["Machine.array_edge", "Machine.memories[].rows"]
sources: []
---
```

`facts` names the fields of `Machine` or of the design that the guide reads.
