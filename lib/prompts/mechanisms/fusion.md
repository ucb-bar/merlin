---
id: mechanisms/fusion
title: Fusion mechanisms
requires: []
any: []
facts: ["Design.numerics.readouts", "Design.software.readout_bindings", "Design.numerics.policy", "Design.numerics.formats"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/fusion.md"]
---

# Fusion mechanisms

Applies when adjacent operations can execute as one region or during the producer's readout, removing intermediate tensors and launches. Fusion must preserve the exact source arithmetic and every live output.

Catalog facet `fusion`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Intermediate bytes written and read back between producer and consumer.
- Launches or commands per fused region versus unfused.
- Register or local storage pressure and occupancy in the fused region.

## Mechanisms

### Fuse a per-output epilogue into the producing reduction (`epilogue_fusion`)

- **Does:** Applies the epilogue during readout or inside the reduction loop instead of as a separate pass over memory.
- **Applies when:** The fused arithmetic is exactly the original ordered arithmetic and the output mapping is unchanged. Traits: any of `accumulator`, `int8_int32acc`. Program prerequisite: pointwise epilogue (bias, scale, activation, narrowing) after a reduction.
- **Target supplies:** Readout operations the hardware performs (scale, activation, narrowing) and their exact rounding. Facts: `Design.numerics.readouts`, `Design.software.readout_bindings`, `Design.numerics.policy`, `Design.numerics.formats`.
- **Evidence it worked:** Intermediate bytes, launches or commands, and exact output comparison.
- **Risks:** Device rounding or saturation that differs from the source contract; register pressure in fused loops.

### Compile a connected pointwise composition with several live outputs (`connected_multioutput`)

- **Does:** Emits one region for a connected pointwise subgraph that produces more than one live output.
- **Applies when:** The composition is qualified against the source and the instruction allocator can hold it. Traits: no hardware trait (generic). Program prerequisite: connected pointwise graph with several live outputs.
- **Target supplies:** Support for every operation in the composition.
- **Evidence it worked:** Source coverage, emitted regions and boundary tensors.
- **Risks:** Not general graph fusion; an unsupported operation must split the region.

### Select a qualified fused hardware operation for adjacent elementwise ops (`physical_composition`)

- **Does:** Maps a sequence of adjacent elementwise operations to one hardware operation whose arithmetic is verified to match.
- **Applies when:** Elements are adjacent and synchronous and the hardware arithmetic is exact for them. Traits: no hardware trait (generic). Program prerequisite: adjacent elementwise operations.
- **Target supplies:** The hardware operation's exact arithmetic. Facts: `Design.numerics.formats`, `Design.numerics.readouts`.
- **Evidence it worked:** Original versus fused arithmetic and the decoded instructions.
- **Risks:** Matching names or approximate numerics are not capability.

### Keep independent epilogue state for each sibling output (`independent_sibling_epilogues`)

- **Does:** Retains each sibling's scale, activation, bias and readout configuration separately when siblings are grouped.
- **Applies when:** The source keeps each result and its own epilogue semantics. Traits: no hardware trait (generic). Program prerequisite: siblings sharing an input, each with its own epilogue.
- **Target supplies:** Which readout state is persistent and what clobbers it between siblings. Facts: `Design.software.readout_bindings`, `Design.numerics.readouts`.
- **Evidence it worked:** Per-result epilogue provenance and decoded state before each readout.
- **Risks:** Grouped siblings reading out with the previous sibling's configuration.

## Correctness hazards

- Device rounding, saturation or activation that differs from the source contract.
- Losing a live output that another consumer needs.
- Readout state (scale, activation) shared across grouped outputs.

## Anti-patterns

- Fusing by matching operation names without checking arithmetic.
- Dropping the unfused path; fusion can lose through spills or lost parallelism.
- Approximating numerics to make a fusion fit.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
