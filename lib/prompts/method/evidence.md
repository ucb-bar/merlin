---
id: method/evidence
title: What counts as evidence
requires: []
any: []
facts: []
sources: ["merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/author_skills/explore-schedules/reference/evidence.md", "merlin-full-model@e7df771e8: packages/merlin-experiments/src/merlin_experiments/phase1/providers/authoring_prompt.py", "merlin-full-model@e7df771e8: src/merlin/targetgen/generalization_prompt.py"]
---

# What counts as evidence

Applies to every claim a compiler author makes about a change: that it is legal, that it computes the
right numbers, and that it is faster. Each claim needs its own kind of evidence, and one never stands
in for another.

## Three separate reports

1. **Source and structural checks.** The pass ran, the emitted program changed the way intended,
   decoded commands carry the intended fields, placement and synchronization checks passed, code size
   stays bounded as shapes grow. This shows the compiler did what you meant. It does not show the
   numbers are right or that anything is faster.
2. **Numerical execution.** The emitted program, run on a functional model or the target, produced
   outputs that match an independent reference (a reference implementation of the source semantics,
   not the compiler's own lowering) within the declared numerical contract: exact for integer paths,
   declared tolerances for floating paths. Cover tails, multiple tiles, long reductions, chains and
   multiple outputs. This shows correctness on those inputs; it is not a proof over the domain.
3. **Performance.** Cycles of the complete call measured on the target (or on a cycle model whose
   accuracy on this regime is established), on the same inputs, before and after, with the spread
   across repeats. This is the only evidence that a change is faster.

Report all three separately, with what was not checked.

## What does not count

- Reading source code or a pass log. A registered pass that the pipeline never consumes changes nothing.
- Functional simulation for performance. It counts instructions, not time.
- A static score (commands, fences, bytes, buffer count) as a speedup. These are diagnostics that
  explain a measured change.
- Modeled resource bookings as measured occupancy; overlapping modeled intervals as proven overlap.
- Agreement on sampled inputs as a proof of a numerical identity (for example, that a rescale and
  saturate sequence matches the reference everywhere). Prove it over the full domain or test the
  boundary values.
- Correct output on a simulator without a cache model as proof of cache maintenance on hardware.
- A cycle win on tiny shapes as a win on large shapes. Measure in the regime you claim.
- Unknown is not zero and not a win. A missing measurement stays visible.

## Refuse when legality cannot be established

- If a fact the transformation relies on (an ordering guarantee, a capacity, a rounding mode, a
  persistence rule) is not derivable from the design description or RTL facts, leave the program
  unchanged or raise. Do not substitute a default.
- A pass that quietly does nothing and reports success is worse than one that refuses loudly.
- Report the missing fact as an open question, naming the field it should come from.

## Good practice

- Keep a correct baseline and compare every variant against it on the same cases and inputs.
- Predict the signal a change should move; check that signal and the cycles.
- Decide on cheaper estimates while measurements are pending, label them as estimates, and revert
  if a later measurement disagrees.
- Record per trial: the change, its legality premises, the numerical result, the measured effect,
  and the open questions.
- Re-measure after combining changes; wins do not add.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
