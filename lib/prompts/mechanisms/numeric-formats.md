---
id: mechanisms/numeric-formats
title: Numerical format mechanisms
requires: []
any: []
facts: ["Design.numerics.formats", "Design.numerics.reductions", "Design.numerics.policy", "Design.numerics.readouts", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Design.software.mappings.*.stages", "Design.software.readout_bindings", "Machine.memories[].accumulates"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/numeric_formats.md"]
---

# Numerical format mechanisms

Applies wherever the target's storage, accumulation and readout formats differ from the source's, or a reduction is split. These mechanisms keep results exact (or within the declared contract) while using the hardware's native formats.

Catalog facet `numeric_formats`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Exact or tolerance comparison against an independent reference, including boundary values.
- Overflow bounds of accumulators over the full input domain.
- Initialization and accumulation counts per output tile.

## Mechanisms

### Prove exact rescale and output saturation (`requant_proof`)

- **Does:** Synthesizes and proves the scale, rounding and saturation that narrow accumulator values to the output format exactly.
- **Applies when:** The accumulator domain is stated completely and the scale arithmetic's semantics are ordered and exact. Traits: requires `int8_int32acc`. Program prerequisite: quantized outputs narrowed from wide accumulators.
- **Target supplies:** Hardware rounding mode, saturation behavior and scale representation. Facts: `Design.numerics.formats`, `Design.numerics.reductions`, `Design.numerics.policy`, `Design.numerics.readouts`.
- **Evidence it worked:** Scale proof, overflow bounds and exact boundary values.
- **Risks:** Agreement on samples is not a full-domain proof; hardware rounding must match the source.

### Preserve reduction seed and order (`ordered_reductions`)

- **Does:** Keeps the original seed and evaluation order of reductions.
- **Applies when:** The reduction is closed and supported and its original order is known. Traits: no hardware trait (generic). Program prerequisite: floating-point reductions.
- **Target supplies:** Accumulator width and exceptional-value behavior. Facts: `Design.numerics.reductions`, `Design.numerics.formats`.
- **Evidence it worked:** Reduction order, accumulator width and exceptional-value behavior.
- **Risks:** Parallel reassociation needs separate numerical permission.

### Schedule chunked full-row normalization (`row_normalization`)

- **Does:** Chunks a row normalization over local storage while computing over the complete row domain.
- **Applies when:** The exponential law, accumulation tree, masking and resources are explicit. Traits: any of `scratchpad`, `register_file`. Program prerequisite: row reductions such as normalization.
- **Target supplies:** Arithmetic support for the required functions and local capacity. Facts: `Machine.memories[].rows`, `Machine.memories[].row_bytes`, `Design.numerics.formats`.
- **Evidence it worked:** Row working set, passes over the data and the numerical error contract.
- **Risks:** Chunking changes accumulation order; complete-domain checks are required.

### Initialize partial sums once and keep accumulate-versus-overwrite semantics (`partial_sum_initialization`)

- **Does:** Seeds each output tile once (with zero or bias) and accumulates every later reduction tile.
- **Applies when:** The original seed and the update order across reduction tiles are exact. Traits: any of `accumulator`, `int8_int32acc`. Program prerequisite: reduction split into tiles.
- **Target supplies:** How a command selects overwrite versus accumulate, decoded from the encoding. Facts: `Design.software.mappings.*.stages`, `Design.software.readout_bindings`, `Machine.memories[].accumulates`.
- **Evidence it worked:** Initialization count, accumulation epochs, bias identity and tail checks.
- **Library entries:** `contract.accumulate`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** Zero input data does not prove an accumulator was initialized; stale sums from a previous tile pass small tests.

## Correctness hazards

- Rounding modes that differ between hardware readout and the source (half-even versus half-up).
- Stale partial sums from a previous tile that pass on zero-heavy test data.
- Reassociated floating reductions without permission.

## Anti-patterns

- Claiming a requantization identity from random samples.
- Hardcoding format widths or rounding; read `Design.numerics`.
- Changing accumulation order to fit a tile without a numerical argument.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
