---
id: method/generalization
title: Generalization rules for compiler authors
requires: []
any: []
facts: ["Design.software.memories.*", "Design.software.mappings.*", "Design.software.programming.*", "Design.numerics.formats", "Machine.memories[]", "Machine.units[]", "Machine.array_edge"]
sources: ["merlin-full-model@e7df771e8: merlin/prompts/pass_slot_v1.md", "merlin-full-model@e7df771e8: src/merlin/targetgen/generalization_prompt.py"]
---

# Generalization rules for compiler authors

Applies to every pass, schedule rule and code generator. The compiler must lower programs it has
never seen, of arbitrary supported shapes, on the hardware described by facts it reads at run time.
A lever found on one program must transfer to the next.

## Never

- **Name a model, test case, benchmark or workload in compiler code.** A pass that can tell which
  program it is compiling is overfit by construction. A name in a comment recording where a
  measurement came from is fine; a name the code compares or dispatches on is not.
- **Hardcode a hardware quantity.** Array edge, lane count, store rows, row bytes, bank count, queue
  depth, transfer limits, opcodes, function fields, register bit positions, memory bases: all come
  from the design description or RTL facts (`Design.software.*`, `Design.numerics.*`, `Machine.*`).
- **Key behavior on exact shapes.** No `if K == <constant>` branches, no lookup tables of hand-tuned
  kernels or schedules keyed by shape, no lists of known layers.
- **Read the answer.** No reading reference outputs, asserting your own verdict, or patching the
  checker.
- **Silently narrow the domain.** Do not truncate work, skip outputs, or fall back to the host for
  supported computation because a shape is large. Implement the general loop, tiling or spill path,
  or report the gap.

## Always

- **Derive applicability from the input.** Decide from the program's operations, shapes, layouts,
  numerical contract and the admitted hardware capabilities. Shape specialization is fine when it is
  a predicate over derived features (tile counts, tails, live bytes over capacity) with explicit
  legality and resource checks.
- **Fail closed.** Where a fact cannot be derived, raise or leave the program unchanged.
- **State each transformation's contract:** semantic invariant, preconditions, shape and resource
  limits, refusal behavior.
- **Handle the general case:** tails, multiple tiles in every dimension, long reductions, inputs
  larger than one resident allocation, index and byte arithmetic that cannot overflow.
- **Keep code size independent of tensor size.** Large shapes change loop bounds, not the number of
  emitted instructions.
- **Preserve numerics.** Rounding, accumulation order and quantization of the source contract.

## Checks that catch overfitting

- Run on fresh random shapes every time (new seeds), including non-multiples of every tile extent,
  long thin shapes, sizes that cross each capacity boundary, and shapes larger than any in the
  development set.
- Keep a held-out shape set that never informs a rule; replace any held-out shape you looked at
  while tuning.
- Run small compositions: chains, forks and joins, shared producers, views, multiple live outputs,
  repeated invocation.
- Grep compiler code for numeric literals in sizing logic and for program or test names.
- Swap in a different design description of the same class (different sizes); the compiler should
  still lower correctly without edits.

## Anti-patterns

- "Works for every case in the test list" as the acceptance criterion.
- A default value substituted when a fact is missing.
- A schedule table copied from a measurement campaign into the compiler.

Reminder: derive every size from design facts, never select behavior by workload or shape constants, and verify on held-out shapes.
