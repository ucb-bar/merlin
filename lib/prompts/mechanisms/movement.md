---
id: mechanisms/movement
title: Data movement mechanisms
requires: []
any: ["explicit_dma", "scratchpad", "register_file"]
facts: ["Machine.units[].in_flight", "Design.software.transfers", "Design.software.memories.*.address_unit", "Design.software.address_spaces", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.array_edge", "Design.software.mappings.*.retained_inputs"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/movement.md"]
---

# Data movement mechanisms

Applies when data reaches local storage through explicit transfers. These mechanisms cut transfer count and redundant bytes; pair them with `communication/dma` for transfer shapes and completion.

Catalog facet `movement`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Transfer count and mean bytes per transfer.
- Requested versus logical bytes per operand.
- Loads per output tile for each operand; above one tile of the reused operand per output tile means reuse is missing.

## Mechanisms

### Split long transfers into legal command rows (`legal_transfer_rows`)

- **Does:** Turns each transfer longer than one command row into the fewest rows the data mover accepts, each with its own completion.
- **Applies when:** The transfer length is static and the mover states its limits. Traits: requires `explicit_dma`.
- **Target supplies:** For each direction, the longest row and the multiples its length and host address must keep, and the number of channels when software waits for each transfer. Facts: `Design.software.transfers`, `Design.software.memories.*.address_unit`.
- **Evidence it worked:** Row count, bytes per row and transfers in flight, from the checker's report.
- **Library entries:** `move.split_rows`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** A row whose length breaks the size rule cannot be split legally; pad the buffer first. Limits may differ between loads and stores.

### Merge adjacent transfers into wider ones (`dma_coalescing`)

- **Does:** Merges adjacent compatible transfer requests into fewer, larger transfers.
- **Applies when:** The original merge legality, fault behavior and per-request bounds are known; adjacency alone grants nothing. Traits: requires `explicit_dma`.
- **Target supplies:** Maximum bytes or rows per transfer, alignment, and fault behavior for merged ranges. Facts: `Machine.units[].in_flight`, `Design.software.memories.*.address_unit`, `Design.software.address_spaces`.
- **Evidence it worked:** Requested versus actual transfer count and bytes.
- **Library entries:** `dense.widen_loads`, `dense.panel_tile_loads`, `dense.segmented_tile_loads`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Merging across a buffer boundary can read unowned memory or exceed the request limit.

### Load contiguous columns into strided local tile rows (`strided_tile_loads`)

- **Does:** Replaces many per-row transfers with one strided transfer that fills a tile's local rows.
- **Applies when:** The local stride and load geometry are declared. Traits: requires `explicit_dma`, `scratchpad`.
- **Target supplies:** The strided transfer form and its encoding, local row pitch, and capacity. Facts: `Design.software.memories.*.address_unit`, `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Machine.array_edge`.
- **Evidence it worked:** Decoded extents and strides, and checks that loaded rows do not overlap live data.
- **Library entries:** `dense.widen_loads`, `dense.panel_tile_loads`, `dense.segmented_tile_loads`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** A wrong stride unit (bytes versus rows) lands data in the wrong rows without any error.

### Eliminate redundant reloads of a resident operand (`rhs_load_elimination`)

- **Does:** Removes reloads of an operand panel whose exact local cells are still live and unmodified.
- **Applies when:** Resident identity is preserved through every intervening compute and clobber. Traits: any of `scratchpad`, `register_file`. Program prerequisite: an operand already resident from an earlier stage.
- **Target supplies:** Invalidation rules and proof of the physical addresses involved. Facts: `Machine.memories[].rows`, `Design.software.mappings.*.retained_inputs`.
- **Evidence it worked:** Retained-operand epochs and emitted load counts.
- **Library entries:** `dense.reuse_array`, `dense.array_retention`, `dense.m_panels`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** A readout or a different operand placed over the same rows invalidates residency.

## Practical notes

- Compare loads per output tile with the reuse the loop order should provide.
- Prefer eliminating a transfer (residency) over making it wider; prefer one strided transfer over many contiguous ones.
- Re-derive transfer limits per design from facts; never copy them between targets.

## Correctness hazards

- Merged transfers that cross buffer boundaries, exceed the request limit or break alignment.
- Stride units confused between bytes and local rows.
- Treating an operand as resident after a readout or another load reused its rows.

## Anti-patterns

- Per-row transfers in an inner loop when a strided form exists.
- Inferring that two transfers may merge because their addresses are adjacent.
- Hardcoded transfer limits or alignment.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
