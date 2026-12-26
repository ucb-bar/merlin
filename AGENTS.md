# Merlin development

- Keep shared compiler mechanisms in Merlin, frontend conversion in model2MLIR, and backend implementations in their external repositories. Within Merlin follow the spec-only rule below.
- Define optimizations from semantics, shapes, layouts, numerical contracts, and hardware facts. Use the same compiler paths across applications.
- Keep numerical policies explicit and compare compiler results with an independent reference.
- Include a runnable example and coverage for each migrated capability. Report source checks, numerical execution, and performance measurements separately.
- Preserve source provenance and license notices. The source lock records pinned revisions for migrated components.
- Use `type(scope): summary` for commits. Publish changes only with authorization.

## Accelerator independence (all sessions, including subagents)

- The only home for accelerator-specific compiler knowledge in this repository is
  `examples/designs/<accelerator>/spec/`. This includes encodings, address and
  bank functions, hazards, timings, layout and numerical policies, ABI and
  image formats and special interpretation of receipts.
  Keep these declarative where possible. A trusted adapter for an external
  format belongs with its spec. Keep evaluator-only reference providers in
  the design's sibling `references/` package. Keep simulator launchers, expert
  inputs and study recipes in `sims/`, `kernels/` and `experiments/` respectively.
  Use ordinary files, with one canonical path each. Never load code from a candidate or a report.
- Shared compiler, CCA, grading, model capture, agent, recipes and libraries
  must select capabilities from the spec. Do not branch on an accelerator
  name, a private opcode, a filename, or a combination of geometry constants
  acting as a fingerprint. Refuse missing facts. Never fall through to another
  accelerator. Do not move a hard-coded fast path into an adapter.
- Do not require new target-authored CCA analyzers. Derive command roles,
  register bindings and access patterns from ISA semantics and mappings.
  Share any missing hardware effects with scheduling. Never put optimization
  verdicts, workload identities or expected expert traces in a hardware spec.
- Tests, docs and experiment invocations may identify the design and record
  measured evidence. They must not provide hidden semantics or implementation
  hints to the compiler. Control arms must not read evaluator-only providers.
- Run the target-boundary tests on every change. Do not increase allowlists,
  hide violations with spelling changes, skip checks or claim portability from
  one target. Include a renamed/independent design and a negative control for
  new shared mechanisms. Report outstanding violations explicitly.
