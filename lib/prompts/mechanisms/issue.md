---
id: mechanisms/issue
title: Command issue mechanisms
requires: []
any: ["rocc", "mmio_csr", "scratchpad", "accumulator", "register_file"]
facts: ["Design.software.programming.ingress", "Design.software.mappings.*.stages", "Design.software.programming.hazard_policy", "Machine.memories[].rows", "Machine.syncs[].orders", "Design.software.address_spaces", "Design.software.memories.*.address_unit"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/issue.md"]
---

# Command issue mechanisms

Applies when the host issues device commands one by one (custom instructions or register writes), so every command and its payload cost host cycles. These mechanisms remove commands and host work; see `communication/rocc` and `communication/mmio-csr` for the interface model.

Catalog facet `issue`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Dynamic host instructions per device command, split into payload construction and the command itself.
- Configuration commands per compute command, especially inside loops.
- Whether the host stalls on a full queue or the device idles waiting for commands.

## Mechanisms

### Remove redundant configuration commands (`configuration_cse`)

- **Does:** Drops a configuration command whose fields equal the decoded persistent state at that point.
- **Applies when:** Persistent state, clobbers and ordering are decoded independently of the generator's intent. Traits: any of `rocc`, `mmio_csr`. Program prerequisite: persistent configuration state.
- **Target supplies:** Which state each configuration writes and which commands clobber it. Facts: `Design.software.programming.ingress`, `Design.software.mappings.*.stages`, `Design.software.programming.hazard_policy`.
- **Evidence it worked:** Configuration counts, decoded state checks and host issue cost.
- **Library entries:** `config.elide`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.
- **Risks:** An assertion in generated code is not state equivalence; unknown clobbers keep the command.

### Delete private writes nothing observes (`dead_private_writes`)

- **Does:** Removes writes to private local storage that are overwritten before any read.
- **Applies when:** Deletion is permitted by the source and every effect on the storage is exact and private. Traits: any of `scratchpad`, `accumulator`, `register_file`.
- **Target supplies:** Decoded effects of every command on local storage. Facts: `Machine.memories[].rows`, `Machine.syncs[].orders`.
- **Evidence it worked:** Writes removed and unchanged observable outputs.
- **Risks:** Stores to memory, MMIO and anything with fault semantics are observable and excluded without proof.

### Compact static command streams into counted host loops (`command_loops`)

- **Does:** Rewrites long straight-line command streams with affine operand progressions as counted host loops.
- **Applies when:** Every dynamic command and operand stays equal and in order. Traits: any of `rocc`, `mmio_csr`. Program prerequisite: affine tile nests.
- **Target supplies:** Nothing beyond the command encoding. Facts: `Design.software.programming.ingress`.
- **Evidence it worked:** Code size, loop bounds, and equivalence of the dynamic command sequence.
- **Risks:** Reduces code size, not dynamic command count; loop overhead can add host cycles.

### Recover counted loops from periodic encoded command runs (`encoded_reroll`)

- **Does:** Folds periodic runs of already-encoded commands back into counted loops.
- **Applies when:** The operand progression across repetitions is closed and exact. Traits: any of `rocc`, `mmio_csr`. Program prerequisite: periodic encoded command stream.
- **Target supplies:** Field layout of the encoded commands. Facts: `Design.software.programming.ingress`.
- **Evidence it worked:** Static bytes versus dynamic instructions executed.
- **Risks:** Unresolved induction variables need a loop-aware dynamic trace to confirm equivalence.

### Reduce repeated host address arithmetic (`host_address_arithmetic`)

- **Does:** Strength-reduces and hoists the integer address and field-packing work that builds command payloads.
- **Applies when:** Index expressions are closed integer expressions and storage bounds are valid. Traits: any of `rocc`, `mmio_csr`. Program prerequisite: integer index expressions in command payloads.
- **Target supplies:** Address units and payload field layout. Facts: `Design.software.address_spaces`, `Design.software.memories.*.address_unit`.
- **Evidence it worked:** Host integer instructions, pointer materialization and the command-submission window.
- **Already done for you:** Merlin removes duplicate scalar integer work and hoists loop-invariant scalars in every program it lowers. Spend effort only on the arithmetic your own conversion adds.
- **Risks:** Overflow or sign errors in strength-reduced pointers appear only on large shapes.

### Hoist loop-invariant configuration out of counted loops (`counted_configuration_cleanup`)

- **Does:** Moves configuration commands that are invariant across a counted loop body to the preheader.
- **Applies when:** Configuration values and their visibility are invariant across the loop body. Traits: any of `rocc`, `mmio_csr`. Program prerequisite: configuration inside counted loops.
- **Target supplies:** The configuration persistence rule: which state survives which commands. Facts: `Design.software.programming.ingress`, `Design.software.mappings.*.stages`, `Design.software.programming.hazard_policy`.
- **Evidence it worked:** Configuration commands per inner iteration, issue cycles and exact outputs.
- **Risks:** A command in the body that resets or reinterprets the configuration makes the hoist wrong.
- **Library entries:** `config.hoist_loops`, `config.counted_cleanup`. `transformations_list` gives each one's call, checker, test and whether it applies to this design.

## Correctness hazards

- Removing configuration whose state was clobbered by an intervening command.
- Deleting writes that are observable (stores to memory, MMIO, fault behavior).
- Address arithmetic that overflows only on large shapes after strength reduction.

## Anti-patterns

- Unrolled command streams whose length grows with tensor size.
- Trusting an assertion in generated code as proof of configuration state.
- Counting static command sites instead of dynamic commands.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
