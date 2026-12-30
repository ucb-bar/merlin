---
id: compute/vector
title: Vector processing units
requires: ["vector"]
any: []
facts: ["Machine.units[].lanes", "Machine.units[].in_flight", "Machine.memories[].rows", "Machine.memories[].row_bytes", "Machine.latencies[]", "Design.numerics.formats", "Design.numerics.reductions"]
sources: []
---

# Vector processing units

Read the vector engine declaration first. A logical vector holds the values
updated by an instruction. Physical SIMD lanes describe how many elements a
datapath can process at once. A register operand in the tensor graph does
not allocate an independent memory.

## Fixed rows

- Keep the logical element count separate from the number of SIMD lanes.
  The ratio alone establishes neither latency nor issue rate.
- Find the physical registers and slots for each read and write. Check
  multi-register values, bank wrapping and reads that remain live after issue.
- Preserve the specified reduction order, intermediate precision and
  rounding points. Check the last partial row and untouched lanes against
  an independent output.

## Variable length

Use the active length and element width at the instruction. Keep masked,
prestart and tail elements distinct. A scheduling proposal needs a legal
group assignment and a reachable configuration. Use the scalable-vector
guide only for an engine with a declared length-control instruction.

## Qualification

Compare the issued register groups and completion events before and after
an optimization. Timing claims need execution evidence on the selected
implementation.
