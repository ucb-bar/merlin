---
id: mechanisms/compiler-control
title: Pass pipeline control
requires: []
any: []
facts: []
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/compiler_control.md"]
---

# Pass pipeline control

Applies to every compiler built from selectable passes. Pass order matters, and only passes whose output reaches emission change anything.

Catalog facet `compiler_control`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- For each pass: did it run, did it change the IR, did emission consume the change.
- The decoded emitted output for each pipeline variant.

## Mechanisms

### Choose pass order through to final decoded output (`checked_pipeline`)

- **Does:** Runs selected schedule passes in a chosen order and validates the result down to the decoded emitted bytes.
- **Applies when:** Encoding and decoding are qualified and budgets are explicit. Traits: no hardware trait (generic).
- **Target supplies:** Encoder and decoder for the target's commands.
- **Evidence it worked:** Transformed IR actually consumed by emission and per-pass validation records.
- **Risks:** A registration list is not realization: applicable passes must execute and change the output.

## Practical notes

- Select passes by the measured bottleneck (`method/roofline-and-bottlenecks`), then confirm each changed the emitted program.
- Decode the final emitted commands and compare them field by field with the schedule's intent.
- Keep pass options as knobs with recorded defaults so variants can be compared on the same cases.
- Keep a baseline pipeline that emits byte-identical output when every optional pass is disabled.

## Correctness hazards

- A pass that runs but whose result is discarded before emission.
- Pass order that invalidates an earlier pass's assumptions.

## Anti-patterns

- Treating a pass registration list as evidence of realization.
- Running every pass indiscriminately instead of selecting by the bottleneck.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
