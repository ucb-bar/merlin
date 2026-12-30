---
id: mechanisms/storage
title: Local storage mechanisms
requires: []
any: ["scratchpad", "accumulator", "register_file"]
facts: ["Machine.array_edge", "Design.software.mappings.*.tile", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.memories[].banks", "Design.numerics.formats", "Design.software.mappings.*.operand_storage", "Design.software.mappings.*.retained_inputs", "Machine.syncs[].orders", "Machine.units[].lanes", "Machine.memories[].accumulates", "Design.software.mappings.*.result_storage", "Design.software.mappings.*.stages", "Design.software.mappings.*.weight_slots", "Design.software.readout_bindings", "Design.numerics.readouts"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/storage.md"]
---

# Local storage mechanisms

Applies when operands and partial sums live in explicitly managed local stores (scratchpad, accumulator, register file). These mechanisms decide what fits, what stays resident and when storage is released; they move traffic and capacity pressure, which is often the dominant cost after issue overhead.

Catalog facet `storage`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Requested bytes per operand over logical tensor bytes (re-fetch ratio).
- Peak live bytes per store against its capacity, and padded versus useful work at tile edges.
- Stationary-operand preload count per compute, and readout rows written to memory and read back.
- Spill bytes, if the target has register files.

## Mechanisms

### Choose tile geometry from operand and accumulator capacities (`capacity_tiles`)

- **Does:** Picks tile extents so the operand stripes and the partial-sum tile fit their stores at the declared element widths, in multiples of the primitive shape.
- **Applies when:** Formats, physical capacities and the primitive compute shape are all declared. Traits: requires `systolic`; any of `scratchpad`, `register_file`.
- **Target supplies:** Capacity of each store in its own address unit, element widths per store, primitive tile shape, alignment and allocation rules. Facts: `Machine.array_edge`, `Design.software.mappings.*.tile`, `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Machine.memories[].banks`, `Design.numerics.formats`.
- **Evidence it worked:** Chosen tile, store capacities, bytes actually allocated, and padded edge work.
- **Library entries:** `dense.compact`, `dense.m_panels`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Fit is legality, not performance: the largest fitting tile can leave no room for a second buffer. Edge tiles must be handled, not padded by reading out of bounds.

### Keep a reusable right-hand operand resident across output tiles (`resident_rhs`)

- **Does:** Loads the complete right-hand operand (or a full-reduction panel of it) once and reuses it for every left-hand and output tile.
- **Applies when:** The operand fits completely alongside disjoint left-hand staging space. Traits: requires `scratchpad`. Program prerequisite: immutable weights or an operand reused by every output tile.
- **Target supplies:** Local store capacity and address unit; which operand the mapping retains. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Design.software.mappings.*.operand_storage`, `Design.software.mappings.*.retained_inputs`.
- **Evidence it worked:** Loads eliminated, checked against loads decoded from the emitted program.
- **Library entries:** `dense.reuse_operands`, `dense.m_panels`, `conv.rhs_residency`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Residency consumes space that double buffering needs. A residency plan grants no overlap or synchronization by itself; invalidate when the operand changes.

### Share one input stripe across sibling contractions (`sibling_input_reuse`)

- **Does:** Loads the shared input stripe once and computes every sibling contraction that reads it before evicting it.
- **Applies when:** The siblings read the exact same value (identity, not equal shape), produce independent outputs, and each keeps its own zero-seed or accumulate semantics. Traits: requires `scratchpad`. Program prerequisite: one value feeding several independent contractions (fan-out).
- **Target supplies:** Primitive and storage bindings for every sibling; accumulator capacity for all live sibling outputs. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Design.software.mappings.*.operand_storage`.
- **Evidence it worked:** Source value identities, load bytes before and after, and live ranges.
- **Library entries:** `dense.shared_lhs_group`, `dense.shared_rhs`, `dense.shared_rhs_panels`, `dense.row_join`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Sibling outputs compete for accumulator space; grouping too many siblings forces spills or smaller tiles.

### Reuse local storage across disjoint temporary lifetimes (`temporary_reuse`)

- **Does:** Places temporaries whose lifetimes do not overlap at the same local addresses, reducing peak footprint.
- **Applies when:** Each command's read and write effects, the bank layout and real completion events are known. Traits: any of `scratchpad`, `accumulator`, `register_file`.
- **Target supplies:** Decoded per-command effects, bank geometry, and completion events that end each lifetime. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Machine.memories[].banks`, `Machine.syncs[].orders`.
- **Evidence it worked:** Peak live bytes, placements and the address offsets in the emitted program.
- **Library entries:** `storage.temporaries`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** A lifetime ends when the last reader completes, not when it is issued. Loop-carried lifetimes need their own proof.

### Spill and reload exactly when local capacity is exceeded (`device_spills`)

- **Does:** Inserts exact spills to memory and reloads when live values exceed register or local capacity, instead of failing the lowering.
- **Applies when:** Register classes, spill semantics and liveness are explicit and refreshed after each change. Traits: requires `register_file`.
- **Target supplies:** Register file capacity per class, spill transport and its cost. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Machine.units[].lanes`.
- **Evidence it worked:** Spill bytes, inserted transfers, and unchanged numerical results.
- **Risks:** Spill traffic can dominate; prefer re-tiling to a smaller working set first, and price spills before accepting them.

### Keep operand staging lifetime separate from partial-sum lifetime (`operand_vs_accumulator_lifetimes`)

- **Does:** Tracks operand slots (free after the last compute that reads them completes) separately from accumulator tiles (live across the whole reduction until readout completes).
- **Applies when:** Operand reads and accumulator updates have distinct, observable completion points. Traits: requires `scratchpad`, `accumulator`.
- **Target supplies:** Completion events for compute and readout; never release storage on descriptor issue alone. Facts: `Machine.memories[].rows`, `Machine.memories[].accumulates`, `Machine.syncs[].orders`, `Design.software.mappings.*.operand_storage`, `Design.software.mappings.*.result_storage`.
- **Evidence it worked:** Independent operand and partial-sum live intervals in the emitted schedule.
- **Risks:** Freeing either store on issue rather than completion corrupts data only under some timings.

### Retain the array-resident stationary operand across consecutive output tiles (`array_weight_retention`)

- **Does:** Skips re-loading the stationary operand into the array when the next compute uses the same block with the same depth and width.
- **Applies when:** The stationary operand identity, depth and width are invariant over the run and the block stays resident in local storage. Traits: requires `systolic`, `scratchpad`. Program prerequisite: consecutive output tiles reusing the same stationary operand block.
- **Target supplies:** Whether the array keeps preloaded operands across computes (preload persistence) as a declared fact, and which commands clobber it. Facts: `Design.software.mappings.*.stages`, `Design.software.mappings.*.retained_inputs`, `Design.software.mappings.*.weight_slots`, `Machine.array_edge`.
- **Evidence it worked:** Stationary-operand preload count, array load cycles and exact outputs.
- **Library entries:** `dense.reuse_array`, `dense.array_retention`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Some commands implicitly reset array state; a persistence assumption without a fact silently computes with stale weights.

### Keep narrowed readout rows local for windowed consumers (`quantized_spatial_readout_cache`)

- **Does:** Keeps rows read out and narrowed from the accumulator in local storage for a following windowed operation instead of writing them to memory and reloading them.
- **Applies when:** The producer's spatial plan is packed, consumer windows are disjoint and caller-owned, and reloading would be exact. Traits: requires `scratchpad`, `accumulator`. Program prerequisite: window consumers (pooling-like) of a convolution output.
- **Target supplies:** Readout narrowing semantics, local capacity, and the supported window shapes checked per source. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Design.software.readout_bindings`, `Design.numerics.readouts`.
- **Evidence it worked:** Readout rows reloaded versus retained, local store occupancy and exact window outputs.
- **Risks:** Retained rows reduce space for the producer's own tiles; check producer activation and narrowing semantics match the unfused path.

## Correctness hazards

- Releasing storage when a command is issued rather than when its last reader completes.
- Placing a new tile over rows an in-flight compute or readout still reads.
- Assuming array or store state persists across commands without a declared persistence fact.
- Edge tiles: shrink or mask, never read or write outside the tensor.

## Anti-patterns

- Hardcoding store rows, bank counts or tile extents; read `Machine.memories[]` and the mapping tile.
- Choosing the largest fitting tile without measuring against a smaller tile with double buffering.
- Counting loads removed in the plan instead of in the emitted program.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
