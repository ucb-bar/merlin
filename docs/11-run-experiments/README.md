# Run experiments

Merlin runs an AI coding agent as the author of an [OOT compiler](../07-out-of-tree-compilers/README.md) and grades what it builds. An experiment compares authors that receive different amounts of help. After this page you know the four amounts and can set up a fair comparison.

[![Authors repair and recheck a compiler against public tests before a frozen revision goes to held-out evaluation.](../assets/figures/agent-workflow.svg)](../assets/figures/agent-workflow.svg)

*The author can act on public diagnostics. Held-out tests evaluate the frozen compiler after the repair loop ends.*

## Experiment levels

An experiment level, EL1 to EL4, is a set of Merlin tools the author may call. Each level adds tools to the one below it (output shortened):

```console
$ merlin agent levels
EL1  raw baseline             (no Merlin tools)
EL2  Merlin infrastructure    design, frontend, oot
EL3  Merlin optimizer         design, frontend, oot, circt, development, lower, schedule, transformations
EL4  Expert analysis          design, frontend, oot, circt, development, lower, schedule, transformations, cca
```

At EL1 the author has its own shell, the specification, the **public tests**, MLIR and LLVM. EL2 adds a generated compiler framework. EL3 adds what an optimizer needs: RTL facts, replay of development cases, lowering, schedule checks and the transformation library. EL4 adds [CCA](../09-common-compute-abstraction/README.md), which compares the author's output with a program written by an expert.

Every author gets correctness feedback and modeled cycles. No author sees the reference outputs or the held-out programs.

## Choose a comparison

| Question | Hold fixed | Change |
|---|---|---|
| Does the compiler framework help? | Fresh start and grader | EL1 → EL2 |
| Does schedule inspection help? | Same generated compiler | [Add the scheduling tool](../../examples/experiments/pilots/scheduling-multi-shape.yaml) |
| Does the library help? | Same compiler and schedule access | [Expose passes and suggestions](../../examples/experiments/pilots/transformation-library.yaml) |
| Does an expert program help? | EL3 optimizer | EL4, from a [frozen compiler](../../examples/experiments/pilots/cca-on-vs-off.yaml) |

Change one thing and hold the rest fixed. A level study starts with no lowering for the device, so it measures the cost of building a compiler. To measure one optimization, start both authors from the same qualified compiler and vary one grant. Afterwards, [the records of a run](read-the-records-of-a-run.md) show what each author consumed and when each grade arrived.

## Pages in reading order

1. [Write and launch a study](write-and-launch-a-study.md)
2. [Choose a compiler profile](choose-a-compiler-profile.md)
3. [Configure the grading tiers](configure-the-grading-tiers.md)
4. [Grade rounds in the background](grade-rounds-in-the-background.md)
5. [Bound rounds, time and cost](bound-rounds-time-and-cost.md)
6. [Run a compiler through stages](run-a-compiler-through-stages.md)
7. [Derive a team from a design](derive-a-team-from-a-design.md)
8. [Start tuning before all checks pass](start-tuning-before-all-checks-pass.md)
9. [Merge parallel compiler changes](merge-parallel-compiler-changes.md)
10. [Reuse simulations within a run](reuse-simulations-within-a-run.md)
11. [Check transfer sizes before scoring](check-transfer-sizes-before-scoring.md)
12. [Compare coordination strategies](compare-coordination-strategies.md)
13. [Triage a failed grade](triage-a-failed-grade.md)
14. [Read the records of a run](read-the-records-of-a-run.md)
15. [Follow the authors of a team](follow-the-authors-of-a-team.md)
16. [Summarize CPU and subprocess time](summarize-cpu-and-subprocess-time.md)
17. [Export the activity of a grade](export-the-activity-of-a-grade.md)
18. [Utilization and service limit formulas](utilization-and-service-limit-formulas.md)
19. [Calibrate service rates from measurements](calibrate-service-rates-from-measurements.md)
20. [Add a hardware counter trace](add-a-hardware-counter-trace.md)
21. [Read the results of a study](read-the-results-of-a-study.md)

Next: [Write and launch a study](write-and-launch-a-study.md)
