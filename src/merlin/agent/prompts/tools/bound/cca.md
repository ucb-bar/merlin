CCA recovers the accelerator commands a RISC-V program issues by interpreting the scalar instruction path.

- `cca_lift(elf | words, out)` runs the program's scalar code exactly and records each accelerator command with its operand values, the instructions that produced them, the payload fields, and the loops around it. The run supplies this design's command description and RTL facts. Use `entry` and `set` (for example `a0=0`) when the entry point is not `main` or needs arguments.
- `cca_show(out)` summarizes a lift (command sites, counts, loops); `cca_show(out, event)` shows one command in full.
- `cca_compare(a, b)` lists how two lifted implementations differ, including hardware capabilities one uses and the other could.
- `cca_analyze(candidate, out)` relates loads to consumers using declared memory, completion, and command effects. When the run supplies a pinned expert catalog, choose a declared `expert_id`. Use the reported assumptions and operand evidence to decide whether a strategy applies to the compiler's current graph. Verify the emitted binary on the numerical and timing gates.
- If granted, `cca_explore` records bounded branches when the lift cannot know an accelerator response. In a cross-target comparison, the destination spec and prepared MLIR let `cca_analyze` check for candidate regions independently.
