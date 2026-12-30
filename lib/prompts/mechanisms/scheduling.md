---
id: mechanisms/scheduling
title: Tile and loop scheduling mechanisms
requires: []
any: ["systolic", "scratchpad", "register_file"]
facts: ["Machine.array_edge", "Machine.memories[].rows", "Design.software.mappings.*.retained_inputs", "Design.software.mappings.*.tile", "Design.software.mappings.*.stages", "Machine.memories[].row_bytes", "Design.software.memories.*.address_unit"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/scheduling.md"]
---

# Tile and loop scheduling mechanisms

Applies when a contraction or convolution is tiled over a compute array or lanes with local storage. These mechanisms choose traversal, block order and loop transforms; use `method/schedule-exploration` to choose among them by measurement.

Catalog facet `scheduling`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Useful over padded work (tile waste).
- Traffic per operand under each traversal.
- Command count and cycles per variant on training and held-out shapes.

## Mechanisms

### Choose output-tile traversal order to expose reuse (`tile_traversal`)

- **Does:** Orders output tiles (row-major, column-major, blocked) so the operand that is reused stays resident longest.
- **Applies when:** Output semantics are unchanged and storage effects stay legal. Traits: requires `systolic`. Program prerequisite: tiled contraction.
- **Target supplies:** Local capacity and which operand the array keeps stationary. Facts: `Machine.array_edge`, `Machine.memories[].rows`, `Design.software.mappings.*.retained_inputs`.
- **Evidence it worked:** Per-shape packing, traffic and complete-call cost.
- **Library entries:** `dense.compact`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** No traversal wins everywhere; the choice must be a predicate over shape and capacity, chosen by measurement.

### Order tile load, preload, compute and store (`block_order`)

- **Does:** Chooses the order of block loads, stationary-operand preloads, computes and stores for a contraction over the on-chip stores.
- **Applies when:** Geometry, capacities and the contraction shape are declared. Traits: requires `systolic`; any of `scratchpad`, `register_file`.
- **Target supplies:** Stage roles of the mapping, store geometry, and a completion check for the lowered sequence. Facts: `Machine.array_edge`, `Design.software.mappings.*.tile`, `Design.software.mappings.*.stages`, `Machine.memories[].rows`, `Machine.memories[].row_bytes`.
- **Evidence it worked:** Schedule IR, physical mapping and the decoded command sequence.
- **Library entries:** `dense.compact`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** An order that is legal for one hazard policy can be illegal for another; re-check synchronization.

### Tile convolution without materializing the full window matrix (`convolution_tiles`)

- **Does:** Keeps output panels live while streaming bounded, reusable reduction panels, instead of building the whole window matrix in memory.
- **Applies when:** Windows, dilation, padding and the primitive geometry are exact. Traits: any of `scratchpad`, `register_file`. Program prerequisite: convolution.
- **Target supplies:** Local capacity, primitive geometry, and whether the device can gather windows itself. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Machine.array_edge`, `Design.software.memories.*.address_unit`.
- **Evidence it worked:** Window reuse, buffer sizes and packing cost.
- **Library entries:** `spatial.grouped_rolling_window`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Host packing versus device gather is a whole-call trade; measure the complete cost, not just device time.

### Split, reorder and unroll loops over axes from the source operands (`source_axis_loop_transforms`)

- **Does:** Discovers loop axes from the source operands and applies typed split, reorder and unroll transforms.
- **Applies when:** Axes come from the original operands and every transformed schedule is re-verified against source, storage and effects. Traits: requires `systolic`. Program prerequisite: tiled loop nest.
- **Target supplies:** Tile and capacity facts that bound split factors. Facts: `Machine.array_edge`, `Design.software.mappings.*.tile`, `Machine.memories[].rows`.
- **Evidence it worked:** Chosen axis order and unroll factors, command count and cycles per variant.
- **Risks:** A transform proposal carries no legality; unrolling grows code size with shape if not bounded.

## Correctness hazards

- An order legal under one hazard policy may be illegal under another; re-run synchronization checks.
- Unrolling that makes code size grow with tensor size.
- Window, dilation and padding semantics changed by convolution tiling.

## Anti-patterns

- One fixed traversal for every shape.
- Selecting a schedule by matching exact dimensions.
- Unbounded unroll factors.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
