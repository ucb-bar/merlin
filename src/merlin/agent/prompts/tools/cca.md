Merlin tools `cca_lift`, `cca_show` and `cca_compare` recover the accelerator commands a RISC-V program issues, without running the accelerator.

- `cca_lift(elf | words, target, facts, out)` runs the program's scalar code exactly and records each accelerator command with its operand values, the instructions that produced them, the payload fields, and the loops around it. `target` is the design's `cca.json`; `facts` is a directory written by `circt_extract`. Use `entry` and `set` (for example `a0=0`) when the entry point is not `main` or needs arguments.
- `cca_show(out)` summarizes a lift (command sites, counts, loops); `cca_show(out, event)` shows one command in full.
- `cca_compare(a, b)` lists how two lifted implementations differ, including hardware capabilities one uses and the other could.
