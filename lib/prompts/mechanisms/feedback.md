---
id: mechanisms/feedback
title: Cost and observation feedback
requires: []
any: []
facts: ["Machine.latencies[].issue", "Machine.latencies[].result", "Machine.latencies[].contended", "Machine.units[].in_flight"]
sources: ["merlin-full-model@e7df771e8: docs/design/joint_optimization_catalog.json", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/pass-library/reference/feedback.md"]
---

# Cost and observation feedback

Applies whenever cost estimates or compiler diagnostics guide decisions. A number is only useful with its kind (exact, estimated, lower bound) and its scope.

Catalog facet `feedback`; machine-readable entries are in `mechanisms/catalog.json`.

## What to measure first

- Scope of each cost: which events, which units, host included or not.
- Measured versus modeled cycles on the same cases.
- Planned versus emitted packing, lifetimes and fusion.

## Mechanisms

### Label costs as exact, estimated or lower bound (`cost_kind`)

- **Does:** Prices a schedule on the machine model and reports which kind of claim the number is.
- **Applies when:** A machine service model and a complete scope are available. Traits: no hardware trait (generic).
- **Target supplies:** Latencies, issue costs and whether each is a contended lower bound. Facts: `Machine.latencies[].issue`, `Machine.latencies[].result`, `Machine.latencies[].contended`, `Machine.units[].in_flight`.
- **Evidence it worked:** Scope and model identity, uncertainty, and non-additive resources.
- **Risks:** Queue waits, non-coherent cache traffic and host costs may be unknown; unknown is not zero.

### Expose planned-versus-emitted packing, lifetime and fusion evidence (`compiler_observation`)

- **Does:** Produces bounded diagnostics comparing what the compiler planned with what it emitted.
- **Applies when:** Source and compiler products are pinned. Traits: no hardware trait (generic).
- **Target supplies:** Nothing hardware-specific.
- **Evidence it worked:** Bounded diagnostics with references to emitted artifacts; unknown stays unknown.
- **Risks:** Runtime waits and savings are absent until measured.

## Practical notes

- A cost model is useful for ordering candidates; only measurements on the target decide.
- Calibrate a model against measurements in the regime you use it for; small-shape agreement does not cover large shapes.
- When a model and a measurement disagree, trust the measurement and record the discrepancy.
- Never sum overlapping unit busy times into a total.

## Correctness hazards

- Summing overlapping unit times.
- Treating unknown costs (queue waits, cache maintenance, host work) as zero.

## Anti-patterns

- Ranking candidates by a lower bound as if it were a prediction.
- Reporting planned savings as achieved savings.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
