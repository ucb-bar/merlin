---
id: mechanisms/packing
title: Preparation and packing mechanisms
requires: []
any: []
facts: ["Design.software.memories.*.address_unit", "Design.software.address_spaces", "Design.software.programming.completion"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/packing.md"]
---

# Preparation and packing mechanisms

Applies to every target with a host that prepares operands (layout changes, padding, casts, weight packing) before the device consumes them. These mechanisms remove repeated or unnecessary preparation and separate one-time setup from per-call cost.

Catalog facet `packing`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Host cycles and bytes spent on preparation per call, split into one-time and per-call.
- Number of times each immutable tensor is prepared.
- Intermediate buffers that exist only to pad or relayout data.

## Mechanisms

### Deduplicate identical preparation views and exact casts (`preparation_cse`)

- **Does:** Shares layout transforms, packings and exact casts computed from the same immutable source.
- **Applies when:** Provenance is pure and immutable and the cast is exact. Traits: no hardware trait (generic). Program prerequisite: immutable tensor views prepared more than once.
- **Target supplies:** Nothing hardware-specific.
- **Evidence it worked:** Preparation count and bytes before and after.
- **Risks:** Does not permit floating-point reassociation or reuse of mutable storage.

### Prepare fixed weights once across calls (`persistent_prepack`)

- **Does:** Packs weights into the device layout once at load time and reuses the prepared buffer for every call.
- **Applies when:** The session proves the weights do not change between calls. Traits: no hardware trait (generic). Program prerequisite: immutable weights; repeated invocation.
- **Target supplies:** Device operand layout and address unit; an invalidation path when weights change. Facts: `Design.software.memories.*.address_unit`, `Design.software.address_spaces`.
- **Evidence it worked:** Preparation lifetime, one-time setup cost and the amortization horizon (calls needed to repay it).
- **Risks:** A 'weight' label alone does not prove immutability. Report setup separately from per-call time.

### Reuse prepared storage through checked borrows (`borrowed_preparation`)

- **Does:** Lets a consumer read a prepared buffer in place under a scoped borrow with producer identity checks, instead of copying it.
- **Applies when:** Producer and consumer layouts are physically validated and the plan is captured before execution. Traits: no hardware trait (generic). Program prerequisite: explicit buffer ownership between producer and consumer.
- **Target supplies:** Target layout and a lifetime witness for the borrowed buffer. Facts: `Design.software.address_spaces`.
- **Evidence it worked:** Borrow scope, producer identity, and checks that no borrowed byte is overwritten.
- **Risks:** A borrow outliving its producer's lifetime reads reused memory.

### Pack windows directly from logically padded inputs (`direct_padding_gather`)

- **Does:** Gathers convolution windows straight from the unpadded input, writing zeros for padded positions, instead of materializing a padded copy first.
- **Applies when:** The gather and zero-fill are exact and static. Traits: no hardware trait (generic). Program prerequisite: padded convolution.
- **Target supplies:** Physical buffer correspondence and the measured host cost of the gather. Facts: `Design.software.memories.*.address_unit`.
- **Evidence it worked:** Intermediate bytes removed and packing instructions before and after.
- **Risks:** Guarded host reads can be slower than a padded copy plus a simple gather; measure the whole host path.

### Separate one-time setup, cold invocation and warm steady state (`cold_warm_state_policy`)

- **Does:** Accounts and optimizes setup, the first call and repeated calls separately, keeping persistent state with explicit invalidation.
- **Applies when:** Stored arguments are immutable and persistent state has an explicit invalidation rule. Traits: no hardware trait (generic). Program prerequisite: repeated invocation; persistent state across calls.
- **Target supplies:** What device and host state persists between calls, and what invalidates it. Facts: `Design.software.programming.completion`.
- **Evidence it worked:** Setup cost, first-call cost, the repeated-call distribution, persistent bytes and invalidation events.
- **Risks:** Reporting only warm calls hides setup; reporting only cold calls hides the benefit of persistence.

## Correctness hazards

- Hoisting preparation of data that can change between calls; immutability must be proven, not labeled.
- Reusing a prepared buffer after its producer's lifetime ended.
- Zero-fill semantics of padded gathers that differ from the source (for example, padding with a nonzero zero point).

## Anti-patterns

- Reporting only warm-call times and hiding setup.
- Preparing weights inside the timed per-call path when they never change.
- Floating-point reassociation justified as 'deduplication'.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
